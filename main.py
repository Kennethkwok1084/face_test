import argparse
import sys
from src.utils.logger import setup_logger
from src.utils.config import load_config
from src.pipeline import cluster, indexer, matcher

logger = setup_logger("Main")

def main():
    parser = argparse.ArgumentParser(description="FaceFusion Automation Pipeline")
    parser.add_argument('stage', choices=['cluster', 'index', 'match', 'all'], help="Stage to run")
    parser.add_argument('--config', default='config/config.yaml', help="Path to config file")
    
    args = parser.parse_args()
    
    try:
        config = load_config(args.config)
    except Exception as e:
        logger.error(f"Failed to load config: {e}")
        sys.exit(1)
        
    logger.info(f"Running stage: {args.stage}")
    
    if args.stage in ['cluster', 'all']:
        cluster.run_clustering(config)
        
    if args.stage in ['index', 'all']:
        indexer.run_indexing(config)
        
    if args.stage in ['match', 'all']:
        matcher.run_matching(config)
        
    logger.info("Done.")

if __name__ == "__main__":
    main()
