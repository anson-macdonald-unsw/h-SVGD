# conda init
# conda deactivate
# conda activate h-svgd-torch

# python -m src.mvn-mixture \
#     --dim-min 100 \
#     --dim-max 1000 \
#     --dim-interval 100 \
#     --num-iterations 2000 \
#     --num-particles 50 \
#     --num-exps 10 \
#     --step-size 0.1 \
#     --initial-particle-variance 2 \
#     --random-seed 42

python -m src.mvn-mixture \
    --dim-min 2 \
    --dim-max 10 \
    --dim-interval 2 \
    --num-iterations 100 \
    --num-particles 20 \
    --num-exps 3 \
    --step-size 0.1 \
    --initial-particle-variance 2 \
    --random-seed 42