import linear_predictor
import tinyshakespeare_experiments, wordlevel_modeling

def main():
    linear_predictor.main(out_file_path = "../report_src/tinyshakespeare_experiments/linear_predictor/")
    tinyshakespeare_experiments.main(out_file_path = "../report_src/tinyshakespeare_experiments/", dataset_path="../datasets/tiny_shakespeare/", hps_path="hyperparams.json")
    wordlevel_modeling.main(out_file_path = "../report_src/wordlevel_modeling/ptb/", dataset_path="../datasets/ptb/", hps_path="best_hyperparam.json", prompt="the school announced that")
    wordlevel_modeling.main(out_file_path = "../report_src/wordlevel_modeling/wikitext-2/", dataset_path="../datasets/wikitext-2/", hps_path="best_hyperparam.json", prompt="The history of machine learning begins" )
    

if __name__ == "__main__":
    main()