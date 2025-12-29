# =============================
# Catalog Price Intelligence System v2.0
# =============================

import pandas as pd
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import KFold
from sklearn.feature_extraction.text import TfidfVectorizer
import re
import string
import gc
import warnings
warnings.filterwarnings("ignore")
from scipy import sparse
from typing import Tuple, List
from collections import defaultdict
import hashlib

# =============================
# System Parameters Repository
# =============================
class SystemParams:
    MAX_VOCAB_SIZE = 50000
    MIN_NGRAM = 1
    MAX_NGRAM = 2
    FOLDS = 5
    STEP_SIZE = 0.05
    MAX_LEAF_NODES = 64
    COLUMN_SAMPLE_RATE = 0.8
    INSTANCE_SAMPLE_RATE = 0.8
    SAMPLE_FREQUENCY = 5
    STOP_TOLERANCE = 50
    BOOST_ROUNDS = 5000
    RNG_SEED = 42
    MIN_DOCUMENT_FREQ = 3
    TINY_VALUE = 1e-8
    REPORT_EVERY = 100
    VERSION = "2.0.1"

# =============================
# Content Sanitization Engine
# =============================

class ContentSanitizer:
    """Performs multi-stage text sanitization"""
    
    def _init_(self):
        self.punct_table = str.maketrans(string.punctuation, ' ' * len(string.punctuation))
        self.url_pattern = re.compile(r'https?://\S+|www\.\S+')
        self.space_pattern = re.compile(r'\s{2,}')
        
    def sanitize(self, raw_text):
        """Execute sanitization pipeline"""
        if pd.isna(raw_text):
            return ""
        
        # Convert to lowercase string
        text = str(raw_text).lower()
        
        # Strip URLs using compiled pattern
        text = self.url_pattern.sub(' ', text)
        
        # Remove punctuation via translation table
        text = text.translate(self.punct_table)
        
        # Collapse multiple spaces
        text = self.space_pattern.sub(' ', text)
        
        # Trim edges
        text = text.strip()
        
        return text if text else ""

class PackSizeDetector:
    """Detects package quantities in product descriptions"""
    
    def _init_(self):
        self.quantity_patterns = [
            re.compile(r'pack\s+of\s+(\d+)', re.IGNORECASE),
            re.compile(r'(\d+)\s*pack', re.IGNORECASE),
            re.compile(r'(\d+)\s*pcs', re.IGNORECASE),
            re.compile(r'(\d+)\s*pieces?', re.IGNORECASE),
            re.compile(r'(\d+)\s*counts?', re.IGNORECASE),
            re.compile(r'(\d+)x', re.IGNORECASE),
        ]
        self.fallback_value = 1
        
    def detect(self, description):
        """Scan for quantity indicators"""
        if not description or pd.isna(description):
            return self.fallback_value
            
        for regex_pattern in self.quantity_patterns:
            match_result = regex_pattern.search(str(description))
            if match_result:
                try:
                    extracted = int(match_result.group(1))
                    if 1 <= extracted <= 1000:  # Sanity check
                        return extracted
                except:
                    continue
        
        return self.fallback_value

# =============================
# Performance Measurement Toolkit
# =============================

class PerformanceMetrics:
    """Collection of evaluation metrics"""
    
    @staticmethod
    def calculate_smape(actual, predicted, epsilon=SystemParams.TINY_VALUE):
        """Symmetric MAPE calculation with numerical stability"""
        actual_arr = np.array(actual, dtype=np.float64)
        pred_arr = np.array(predicted, dtype=np.float64)
        
        # Compute absolute values
        abs_actual = np.abs(actual_arr)
        abs_pred = np.abs(pred_arr)
        
        # Safe denominator construction
        denominator = (abs_actual + abs_pred) / 2.0
        denominator = np.clip(denominator, epsilon, None)
        
        # Error calculation
        numerator = np.abs(pred_arr - actual_arr)
        percentage_errors = numerator / denominator
        
        # Aggregate to percentage
        smape_result = np.mean(percentage_errors) * 100.0
        
        return smape_result
    
    @staticmethod
    def calculate_mae(y_actual, y_predicted):
        """Mean Absolute Error computation"""
        actual_array = np.asarray(y_actual, dtype=np.float64)
        pred_array = np.asarray(y_predicted, dtype=np.float64)
        
        absolute_errors = np.abs(actual_array - pred_array)
        mean_error = np.mean(absolute_errors)
        
        return mean_error
    
    @staticmethod
    def calculate_rmse(y_actual, y_predicted):
        """Root Mean Squared Error"""
        actual_array = np.asarray(y_actual, dtype=np.float64)
        pred_array = np.asarray(y_predicted, dtype=np.float64)
        
        squared_errors = (actual_array - pred_array) ** 2
        mse = np.mean(squared_errors)
        rmse = np.sqrt(mse)
        
        return rmse

# =============================
# Data Repository Manager
# =============================

class DataRepository:
    """Manages data loading and basic validation"""
    
    def _init_(self):
        self.training_set = None
        self.testing_set = None
        self.loaded = False
        
    def fetch_datasets(self, train_location, test_location):
        """Load datasets from file paths"""
        print(f"\n{'#' * 70}")
        print(f"# DATA ACQUISITION MODULE - v{SystemParams.VERSION}")
        print(f"{'#' * 70}\n")
        
        print(f"[INFO] Loading training data from: {train_location}")
        self.training_set = pd.read_csv(train_location)
        
        print(f"[INFO] Loading test data from: {test_location}")
        self.testing_set = pd.read_csv(test_location)
        
        print(f"\n[STATS] Training samples: {len(self.training_set):,}")
        print(f"[STATS] Test samples: {len(self.testing_set):,}")
        print(f"[STATS] Training columns: {self.training_set.shape[1]}")
        print(f"[STATS] Test columns: {self.testing_set.shape[1]}")
        
        # Validation
        if len(self.training_set) == 0:
            raise ValueError("Training set is empty!")
        if len(self.testing_set) == 0:
            raise ValueError("Test set is empty!")
            
        self.loaded = True
        print(f"\n[SUCCESS] Data loaded successfully\n")
        
        return self.training_set, self.testing_set

# =============================
# Feature Engineering Factory
# =============================

class FeatureFactory:
    """Constructs features from raw data"""
    
    def _init_(self):
        self.text_sanitizer = ContentSanitizer()
        self.pack_detector = PackSizeDetector()
        self.tfidf_engine = None
        self.feature_names = []
        
    def process_text_columns(self, df_train, df_test, text_column="catalog_content"):
        """Clean text content in both datasets"""
        print(f"\n{'=' * 70}")
        print(f"TEXT SANITIZATION MODULE")
        print(f"{'=' * 70}\n")
        
        # Handle nulls first
        df_train[text_column] = df_train[text_column].fillna("")
        df_test[text_column] = df_test[text_column].fillna("")
        
        print(f"[INFO] Sanitizing {len(df_train)} training texts...")
        cleaned_train = []
        for idx, text in enumerate(df_train[text_column]):
            cleaned = self.text_sanitizer.sanitize(text)
            cleaned_train.append(cleaned)
            if (idx + 1) % 10000 == 0:
                print(f"  Processed {idx + 1:,} texts...")
        
        print(f"\n[INFO] Sanitizing {len(df_test)} test texts...")
        cleaned_test = []
        for idx, text in enumerate(df_test[text_column]):
            cleaned = self.text_sanitizer.sanitize(text)
            cleaned_test.append(cleaned)
            if (idx + 1) % 10000 == 0:
                print(f"  Processed {idx + 1:,} texts...")
        
        df_train[text_column] = cleaned_train
        df_test[text_column] = cleaned_test
        
        print(f"\n[SUCCESS] Text sanitization complete\n")
        
        return df_train, df_test
    
    def extract_numeric_features(self, df_train, df_test, text_column="catalog_content"):
        """Extract numerical features from text"""
        print(f"\n{'=' * 70}")
        print(f"NUMERIC FEATURE EXTRACTION MODULE")
        print(f"{'=' * 70}\n")
        
        print("[INFO] Extracting pack quantities...")
        
        train_quantities = [self.pack_detector.detect(txt) for txt in df_train[text_column]]
        test_quantities = [self.pack_detector.detect(txt) for txt in df_test[text_column]]
        
        df_train["pack_quantity"] = train_quantities
        df_test["pack_quantity"] = test_quantities
        
        # Additional numeric features
        df_train["text_length"] = df_train[text_column].str.len()
        df_test["text_length"] = df_test[text_column].str.len()
        
        df_train["word_count"] = df_train[text_column].str.split().str.len()
        df_test["word_count"] = df_test[text_column].str.split().str.len()
        
        self.feature_names = ["pack_quantity", "text_length", "word_count"]
        
        print(f"[SUCCESS] Extracted {len(self.feature_names)} numeric features")
        print(f"[INFO] Features: {self.feature_names}\n")
        
        return df_train, df_test
    
    def vectorize_text(self, train_corpus, test_corpus):
        """Generate TF-IDF sparse matrices"""
        print(f"\n{'=' * 70}")
        print(f"TEXT VECTORIZATION MODULE")
        print(f"{'=' * 70}\n")
        
        print(f"[INFO] Initializing TF-IDF vectorizer...")
        print(f"  Max features: {SystemParams.MAX_VOCAB_SIZE:,}")
        print(f"  N-gram range: ({SystemParams.MIN_NGRAM}, {SystemParams.MAX_NGRAM})")
        print(f"  Min document frequency: {SystemParams.MIN_DOCUMENT_FREQ}")
        
        self.tfidf_engine = TfidfVectorizer(
            max_features=SystemParams.MAX_VOCAB_SIZE,
            ngram_range=(SystemParams.MIN_NGRAM, SystemParams.MAX_NGRAM),
            sublinear_tf=True,
            min_df=SystemParams.MIN_DOCUMENT_FREQ,
            strip_accents='unicode',
            analyzer='word',
            token_pattern=r'\w{1,}',
            dtype=np.float32
        )
        
        print(f"\n[INFO] Fitting vectorizer on training corpus...")
        sparse_train = self.tfidf_engine.fit_transform(train_corpus)
        
        print(f"[INFO] Transforming test corpus...")
        sparse_test = self.tfidf_engine.transform(test_corpus)
        
        vocab_size = len(self.tfidf_engine.vocabulary_)
        print(f"\n[STATS] Vocabulary size: {vocab_size:,}")
        print(f"[STATS] Train matrix shape: {sparse_train.shape}")
        print(f"[STATS] Test matrix shape: {sparse_test.shape}")
        print(f"[STATS] Train sparsity: {100 * (1 - sparse_train.nnz / np.prod(sparse_train.shape)):.2f}%")
        
        print(f"\n[SUCCESS] Text vectorization complete\n")
        
        return sparse_train, sparse_test
    
    def assemble_features(self, sparse_train, sparse_test, df_train, df_test):
        """Combine sparse text features with dense numeric features"""
        print(f"\n{'=' * 70}")
        print(f"FEATURE ASSEMBLY MODULE")
        print(f"{'=' * 70}\n")
        
        print(f"[INFO] Extracting dense numeric features...")
        dense_train = df_train[self.feature_names].values.astype(np.float32)
        dense_test = df_test[self.feature_names].values.astype(np.float32)
        
        print(f"[INFO] Stacking sparse and dense features...")
        combined_train = sparse.hstack([sparse_train, dense_train], format='csr')
        combined_test = sparse.hstack([sparse_test, dense_test], format='csr')
        
        print(f"\n[STATS] Final train shape: {combined_train.shape}")
        print(f"[STATS] Final test shape: {combined_test.shape}")
        print(f"[SUCCESS] Feature assembly complete\n")
        
        return combined_train, combined_test

# =============================
# Gradient Boosting Ensemble Trainer
# =============================

class GBMEnsemble:
    """Manages ensemble training with K-Fold CV"""
    
    def _init_(self):
        self.config = self._build_configuration()
        self.models = []
        self.metrics_engine = PerformanceMetrics()
        self.fold_results = defaultdict(list)
        
    def _build_configuration(self):
        """Construct LightGBM hyperparameter dictionary"""
        configuration = {
            "objective": "regression",
            "metric": "mae",
            "boosting_type": "gbdt",
            "learning_rate": SystemParams.STEP_SIZE,
            "num_leaves": SystemParams.MAX_LEAF_NODES,
            "feature_fraction": SystemParams.COLUMN_SAMPLE_RATE,
            "bagging_fraction": SystemParams.INSTANCE_SAMPLE_RATE,
            "bagging_freq": SystemParams.SAMPLE_FREQUENCY,
            "verbose": -1,
            "random_state": SystemParams.RNG_SEED,
            "force_col_wise": True,
            "min_child_samples": 20,
            "reg_alpha": 0.1,
            "reg_lambda": 0.1
        }
        return configuration
    
    def cross_validate_and_train(self, features, targets, holdout_features):
        """Execute complete CV training pipeline"""
        print(f"\n{'#' * 70}")
        print(f"# ENSEMBLE TRAINING MODULE")
        print(f"{'#' * 70}\n")
        
        # Initialize cross-validator
        cv_generator = KFold(
            n_splits=SystemParams.FOLDS,
            shuffle=True,
            random_state=SystemParams.RNG_SEED
        )
        
        # Prepare storage
        oof_predictions = np.zeros(features.shape[0], dtype=np.float32)
        holdout_predictions = np.zeros(holdout_features.shape[0], dtype=np.float32)
        
        # Training loop
        current_fold = 0
        for train_indices, valid_indices in cv_generator.split(features):
            current_fold += 1
            
            print(f"\n{'*' * 70}")
            print(f"FOLD {current_fold} of {SystemParams.FOLDS}")
            print(f"{'*' * 70}\n")
            
            # Split data
            X_train_fold = features[train_indices]
            X_valid_fold = features[valid_indices]
            y_train_fold = targets.iloc[train_indices]
            y_valid_fold = targets.iloc[valid_indices]
            
            print(f"[INFO] Train size: {X_train_fold.shape[0]:,}")
            print(f"[INFO] Valid size: {X_valid_fold.shape[0]:,}")
            
            # Create LightGBM datasets
            lgb_train_set = lgb.Dataset(
                X_train_fold,
                label=y_train_fold.values,
                free_raw_data=False
            )
            
            lgb_valid_set = lgb.Dataset(
                X_valid_fold,
                label=y_valid_fold.values,
                reference=lgb_train_set,
                free_raw_data=False
            )
            
            # Train model
            print(f"\n[INFO] Training LightGBM model...\n")
            booster = lgb.train(
                self.config,
                lgb_train_set,
                valid_sets=[lgb_train_set, lgb_valid_set],
                valid_names=["train", "valid"],
                num_boost_round=SystemParams.BOOST_ROUNDS,
                callbacks=[
                    lgb.early_stopping(stopping_rounds=SystemParams.STOP_TOLERANCE),
                    lgb.log_evaluation(period=SystemParams.REPORT_EVERY)
                ]
            )
            
            # Generate predictions
            best_iter = booster.best_iteration
            print(f"\n[INFO] Best iteration: {best_iter}")
            
            oof_predictions[valid_indices] = booster.predict(
                X_valid_fold,
                num_iteration=best_iter
            )
            
            holdout_predictions += booster.predict(
                holdout_features,
                num_iteration=best_iter
            ) / SystemParams.FOLDS
            
            # Calculate metrics
            y_valid_original = np.expm1(y_valid_fold.values)
            oof_valid_original = np.expm1(oof_predictions[valid_indices])
            
            fold_mae = self.metrics_engine.calculate_mae(y_valid_original, oof_valid_original)
            fold_rmse = self.metrics_engine.calculate_rmse(y_valid_original, oof_valid_original)
            
            self.fold_results['mae'].append(fold_mae)
            self.fold_results['rmse'].append(fold_rmse)
            self.fold_results['best_iteration'].append(best_iter)
            
            print(f"\n[RESULTS] Fold {current_fold} Metrics:")
            print(f"  MAE:  {fold_mae:.6f}")
            print(f"  RMSE: {fold_rmse:.6f}")
            
            self.models.append(booster)
            
            # Memory cleanup
            del lgb_train_set, lgb_valid_set, X_train_fold, X_valid_fold
            del y_train_fold, y_valid_fold
            gc.collect()
        
        # Summary statistics
        print(f"\n{'=' * 70}")
        print(f"CROSS-VALIDATION SUMMARY")
        print(f"{'=' * 70}")
        print(f"Mean MAE:  {np.mean(self.fold_results['mae']):.6f} ± {np.std(self.fold_results['mae']):.6f}")
        print(f"Mean RMSE: {np.mean(self.fold_results['rmse']):.6f} ± {np.std(self.fold_results['rmse']):.6f}")
        print(f"Mean Best Iteration: {np.mean(self.fold_results['best_iteration']):.0f}")
        print(f"{'=' * 70}\n")
        
        return oof_predictions, holdout_predictions

# =============================
# Master Pipeline Controller
# =============================

class MasterPipeline:
    """Orchestrates entire ML workflow"""
    
    def _init_(self, train_path, test_path):
        self.train_file = train_path
        self.test_file = test_path
        self.data_repo = DataRepository()
        self.feature_factory = FeatureFactory()
        self.model_ensemble = GBMEnsemble()
        self.metrics = PerformanceMetrics()
        
    def run(self):
        """Execute complete pipeline from data to predictions"""
        print(f"\n{'#' * 70}")
        print(f"# MASTER PIPELINE CONTROLLER INITIATED")
        print(f"# System Version: {SystemParams.VERSION}")
        print(f"{'#' * 70}\n")
        
        # Stage 1: Data Loading
        train_df, test_df = self.data_repo.fetch_datasets(self.train_file, self.test_file)
        
        # Stage 2: Text Processing
        train_df, test_df = self.feature_factory.process_text_columns(train_df, test_df)
        
        # Stage 3: Numeric Feature Extraction
        train_df, test_df = self.feature_factory.extract_numeric_features(train_df, test_df)
        
        # Stage 4: Text Vectorization
        train_sparse, test_sparse = self.feature_factory.vectorize_text(
            train_df["catalog_content"],
            test_df["catalog_content"]
        )
        
        # Stage 5: Feature Assembly
        X_train_assembled, X_test_assembled = self.feature_factory.assemble_features(
            train_sparse, test_sparse, train_df, test_df
        )
        
        # Stage 6: Target Transformation
        print(f"\n{'=' * 70}")
        print(f"TARGET TRANSFORMATION MODULE")
        print(f"{'=' * 70}\n")
        
        price_values = train_df["price"].values
        log_prices = np.log1p(price_values)
        log_price_series = pd.Series(log_prices, index=train_df.index)
        
        print(f"[INFO] Target variable: price")
        print(f"[INFO] Transformation: log1p")
        print(f"[STATS] Original range: [{price_values.min():.2f}, {price_values.max():.2f}]")
        print(f"[STATS] Transformed range: [{log_prices.min():.4f}, {log_prices.max():.4f}]")
        print(f"[SUCCESS] Target transformation complete\n")
        
        # Stage 7: Model Training
        oof_log_preds, test_log_preds = self.model_ensemble.cross_validate_and_train(
            X_train_assembled,
            log_price_series,
            X_test_assembled
        )
        
        # Stage 8: Inverse Transform
        print(f"\n{'=' * 70}")
        print(f"PREDICTION TRANSFORMATION MODULE")
        print(f"{'=' * 70}\n")
        
        final_test_preds = np.expm1(test_log_preds)
        final_oof_preds = np.expm1(oof_log_preds)
        original_targets = np.expm1(log_prices)
        
        print(f"[INFO] Applying inverse transformation (expm1)")
        print(f"[STATS] Final prediction range: [{final_test_preds.min():.2f}, {final_test_preds.max():.2f}]")
        print(f"[SUCCESS] Predictions transformed to original scale\n")
        
        # Stage 9: Submission Generation
        print(f"\n{'=' * 70}")
        print(f"SUBMISSION GENERATION MODULE")
        print(f"{'=' * 70}\n")
        
        submission_df = pd.DataFrame({
            "sample_id": test_df["sample_id"].values,
            "price": final_test_preds
        })
        
        output_file = "test_out.csv"
        submission_df.to_csv(output_file, index=False)
        
        print(f"[INFO] Submission file: {output_file}")
        print(f"[INFO] Records written: {len(submission_df):,}")
        print(f"[SUCCESS] Submission file generated successfully\n")
        
        # Stage 10: Final Evaluation
        print(f"\n{'=' * 70}")
        print(f"FINAL PERFORMANCE EVALUATION")
        print(f"{'=' * 70}\n")
        
        overall_smape = self.metrics.calculate_smape(original_targets, final_oof_preds)
        overall_mae = self.metrics.calculate_mae(original_targets, final_oof_preds)
        overall_rmse = self.metrics.calculate_rmse(original_targets, final_oof_preds)
        
        print(f"Out-of-Fold Performance:")
        print(f"  SMAPE: {overall_smape:.4f}%")
        print(f"  MAE:   {overall_mae:.6f}")
        print(f"  RMSE:  {overall_rmse:.6f}")
        
        print(f"\n{'#' * 70}")
        print(f"# PIPELINE EXECUTION COMPLETED SUCCESSFULLY")
        print(f"{'#' * 70}\n")
        
        # Cleanup
        gc.collect()
        
        results = {
            'submission': submission_df,
            'smape': overall_smape,
            'mae': overall_mae,
            'rmse': overall_rmse,
            'fold_metrics': self.model_ensemble.fold_results
        }
        
        return results

# =============================
# Application Entry Point
# =============================

def initialize_and_execute():
    """Bootstrap and run the complete system"""
    
    # File paths
    training_data_path = "/student_resource_dataset_train.csv"
    testing_data_path = "/student_resource_dataset_test.csv"
    
    # Create pipeline instance
    pipeline = MasterPipeline(training_data_path, testing_data_path)
    
    # Execute pipeline
    results = pipeline.run()
    
    return results

if _name_ == "_main_":
    execution_results = initialize_and_execute()