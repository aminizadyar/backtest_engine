from configs.get_config import get_cfg
from utils.general_utils import parse_args
from modules.dataloader.EquityDataLoaderCSV import EquityDataLoaderCSV
from modules.strategies.StylizedMomentumStrategy import StylizedMomentumStrategy

def setup(args):
    cfg = get_cfg()
    cfg.merge_from_file(args.config_file)
    return cfg


def main():
    args = parse_args()
    cfg = setup(args)
    data = EquityDataLoaderCSV(cfg)
    strat = StylizedMomentumStrategy("stylized_momentum_strategy", data, cfg, start_date="2015-01-01")
    strat.run()
    pkl_path = strat.save()     # -> cfg.OUTPUT.ROOT/<timestamp>/pickled if no explicit dir is passed
    strat2 = StylizedMomentumStrategy.load(pkl_path)    # Reload just to verify pickling works
    strat2.portfolio_report()    # -> cfg.OUTPUT.ROOT/<timestamp>/portfolio_report/

if __name__ == "__main__":
    import sys
    if len(sys.argv) == 1:
        sys.argv.extend(["-c", "configs/stylized_momentum_strategy_config.yaml"])
    main()
