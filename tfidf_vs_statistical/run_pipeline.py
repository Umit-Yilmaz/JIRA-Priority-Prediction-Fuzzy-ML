"""
Master Pipeline Runner
Executes the complete experimental pipeline in correct order
"""

import subprocess
import logging
from pathlib import Path
import sys

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def run_script(script_path: str, description: str):
    """
    Run a Python script and handle errors
    
    Args:
        script_path: Path to the script
        description: Human-readable description of the step
    """
    logger.info("\n" + "="*70)
    logger.info(f"STEP: {description}")
    logger.info("="*70 + "\n")
    
    try:
        result = subprocess.run(
            [sys.executable,script_path],
            check=True,
            capture_output=True,
            text=True
        )
        logger.info(result.stdout)
        logger.info(f"✅ {description} completed successfully")
        
    except subprocess.CalledProcessError as e:
        logger.error(f"❌ {description} failed")
        logger.error(f"Error output:\n{e.stderr}")
        raise


def main():
    """Execute the complete pipeline"""
    logger.info("\n" + "="*70)
    logger.info("FUZZY-FOCUSED JIRA PRIORITY PREDICTION - MASTER PIPELINE")
    logger.info("="*70 + "\n")
    
    base_dir = Path(__file__).parent
    
    # Phase 1: Common Preprocessing
    logger.info("📊 PHASE 1: COMMON DATA PREPROCESSING")
    run_script(base_dir / "preprocessing" / "data_loader.py", "Data Loading & Splitting")
    run_script(base_dir / "preprocessing" / "feature_engineer.py", "Feature Engineering")
    
    # Phase 2: Experiment 1 - TF-IDF Features
    logger.info("\n🔬 PHASE 2: EXPERIMENT 1 - TF-IDF FEATURES")
    run_script(base_dir / "experiment1" / "text_processor.py", "Exp1: TF-IDF Extraction")
    run_script(base_dir / "experiment1" / "smote_balancer.py", "Exp1: SMOTE Balancing")
    run_script(base_dir / "experiment1" / "train_ml.py", "Exp1: ML Model Training")
    run_script(base_dir / "experiment1" / "fuzzy_classifier.py", "Exp1: Fuzzy Classification")
    
    # Phase 3: Experiment 2 - Statistical Features
    logger.info("\n🔬 PHASE 3: EXPERIMENT 2 - STATISTICAL FEATURES")
    run_script(base_dir / "experiment2" / "stat_feature_extractor.py", "Exp2: Statistical Feature Extraction")
    run_script(base_dir / "experiment2" / "smote_balancer.py", "Exp2: SMOTE Balancing")
    run_script(base_dir / "experiment2" / "train_ml.py", "Exp2: ML Model Training")
    run_script(base_dir / "experiment2" / "fuzzy_classifier.py", "Exp2: Fuzzy Classification")
    
    # Phase 4: Ablation Study
    logger.info("\n🔍 PHASE 4: ABLATION STUDY")
    run_script(base_dir / "ablation" / "urgency_impact_ablation.py", "URGENCY/IMPACT Ablation Study")
    
    logger.info("\n" + "="*70)
    logger.info("✅ COMPLETE PIPELINE FINISHED SUCCESSFULLY!")
    logger.info("="*70)
    logger.info("\n📁 Results Location:")
    logger.info(f"  • Experiment 1: {base_dir / 'results' / 'experiment1'}")
    logger.info(f"  • Experiment 2: {base_dir / 'results' / 'experiment2'}")
    logger.info(f"  • Ablation Study: {base_dir / 'results' / 'ablation'}")
    logger.info(f"\n📊 Models Location:")
    logger.info(f"  • Experiment 1: {base_dir / 'models' / 'experiment1'}")
    logger.info(f"  • Experiment 2: {base_dir / 'models' / 'experiment2'}")
    logger.info("\n")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        logger.error(f"\n❌ Pipeline failed with error: {e}")
        sys.exit(1)
