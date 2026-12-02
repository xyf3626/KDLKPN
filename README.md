Data Preparation

BMFR Dataset: https://github.com/maZZZu/bmfr/issues/2



Run create\_depth.py and data\_preprocess.py to obtain the depth maps and temporally accumulated colors.



Run time\_mask\_cuda.py and spatial\_mask\_cuda.py to compute temporal and spatial masks.



The specific parameters for the spatial mask of each scene are as follows:



classroom: albedo weight: 0.4 / normal weight: 0.3 / depth weight: 0.3 / threshold\_k: 0.7



sponza: albedo weight: 0.5 / normal weight: 0.2 / depth weight: 0.3 / threshold\_k: 0.7



san-miguel: albedo weight: 0.4 / normal weight: 0.3 / depth weight: 0.3 / threshold\_k: 1.7



livingroom: albedo weight: 0.6 / normal weight: 0.2 / depth weight: 0.2 / threshold\_k: 0.6



sponza-m-l: albedo weight: 0.5 / normal weight: 0.2 / depth weight: 0.8 / threshold\_k: 0.8



Runtime Pipeline

Run the tensor\_rt.py script, which mainly consists of two parts:



Inference part: Runs network inference to output the filtering kernel weights.



Reconstruction part: Performs image reconstruction via CUDA kernels to output the final denoised result.



Model Training Process

First, run teacher\_train.py to train the teacher network.



Run dil\_train.py for distillation training to obtain a 720p student network with a base-depth=14.



Run fine\_tune\_training.py (Note: you wrote fine\_tine\_training.py in the original text) to fine-tune the obtained student model weights to acquire a student network suitable for 420p with a base-depth=8 (pay attention to the resolution of the training data).



Certainly, if targeting only 420p, you can also directly use the base-depth=8 model as the student network for distillation training.





