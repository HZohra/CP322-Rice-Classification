"""Run Member 4's experiments end to end.  Usage: python run_all.py path/to/Rice_Cammeo_Osmancik.arff"""
import sys
import exp_feature_removal, exp_coef_stability

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python run_all.py path/to/Rice_Cammeo_Osmancik.arff")
    exp_feature_removal.main(sys.argv[1])
    exp_coef_stability.main(sys.argv[1])
