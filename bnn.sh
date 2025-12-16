# conda init
# conda deactivate
# conda activate h-svgd-torch

# python -m src.bnn --data-path boston.csv --num-experiments 20 --num-particles 20 --batch-size 100 --num-iterations 2000 --num-hidden-nodes 50
# python -m src.bnn --data-path concrete.arff --num-experiments 20 --num-particles 20 --batch-size 100 --num-iterations 2000 --num-hidden-nodes 50
# python -m src.bnn --data-path energy.csv --num-experiments 20 --num-particles 20 --batch-size 100 --num-iterations 2000 --num-hidden-nodes 50
# python -m src.bnn --data-path kin8nm.arff --num-experiments 20 --num-particles 20 --batch-size 100 --num-iterations 2000 --num-hidden-nodes 50
# python -m src.bnn --data-path yacht.csv --num-experiments 20 --num-particles 20 --batch-size 100 --num-iterations 2000 --num-hidden-nodes 50
# python -m src.bnn --data-path combined.csv --num-experiments 20 --num-particles 20 --batch-size 100 --num-iterations 2000 --num-hidden-nodes 50
# python -m src.bnn --data-path naval.csv --num-experiments 20 --num-particles 20 --batch-size 100 --num-iterations 2000 --num-hidden-nodes 50
# python -m src.bnn --data-path protein.csv --num-experiments 5 --num-particles 20 --batch-size 100 --num-iterations 2000 --num-hidden-nodes 100
# python -m src.bnn --data-path wine.arff --num-experiments 20 --num-particles 20 --batch-size 100 --num-iterations 2000 --num-hidden-nodes 50
# python -m src.bnn --data-path year.csv --num-experiments 3 --num-particles 20 --batch-size 1000 --num-iterations 2000 --num-hidden-nodes 100


python -m src.bnn --data-path boston.csv --num-experiments 3 --num-particles 20 --batch-size 100 --num-iterations 100 --num-hidden-nodes 20
python -m src.bnn --data-path concrete.arff --num-experiments 3 --num-particles 20 --batch-size 100 --num-iterations 100 --num-hidden-nodes 20
python -m src.bnn --data-path energy.csv --num-experiments 3 --num-particles 20 --batch-size 100 --num-iterations 100 --num-hidden-nodes 20
python -m src.bnn --data-path kin8nm.arff --num-experiments 3 --num-particles 20 --batch-size 100 --num-iterations 100 --num-hidden-nodes 20
python -m src.bnn --data-path yacht.csv --num-experiments 3 --num-particles 20 --batch-size 100 --num-iterations 100 --num-hidden-nodes 20

python -m src.bnn_energy_dist_plot --samples-dir bnn/samples --output-dir bnn/img --batch-size 4096