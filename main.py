import sys
from experiments.mlp_experiments import run_mlp_experiments
from experiments.cnn_experiments import run_cnn_experiments

def main():
    if len(sys.argv) < 2:
            print("Usage: python main.py [mlp | cnn | both]")
            sys.exit(1)

    arg1 = sys.argv[1]

    if arg1 == 'mlp':
        run_mlp_experiments()
    elif arg1 == 'cnn':
        run_cnn_experiments()
    elif arg1 == 'both':
        run_mlp_experiments()
        run_cnn_experiments()
    else:
        raise ValueError('Invalid argument.')

if __name__ == '__main__':
    main()