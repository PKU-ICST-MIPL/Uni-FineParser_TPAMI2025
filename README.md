# Human-Centric Fine-Grained Action Quality Assessment

Authors: [Jinglin Xu](https://xujinglin.github.io/), [Sibo Yin](http://39.108.48.32/mipl/news/news.php?id=CHyisibo), [Yuxin Peng](http://39.108.48.32/mipl/pengyuxin/)

This repository contains the PyTorch implementation for Uni-FineParser. (TPAMI 2025)

[[paper]](https://ieeexplore.ieee.org/document/10946879)

## Overview

<center>
    <img style="border-radius: 0.3125em;
    box-shadow: 0 2px 4px 0 rgba(34,36,38,.12),0 2px 10px 0 rgba(34,36,38,.08);" 
    src="imgs/top.png" width = "100%" alt=""/>
    <br>
    <div style="color:orange; border-bottom: 1px solid #d9d9d9;
    display: inline-block;
    color: #999;
    padding: 2px;">
  	</div>
</center>

<center>
    <img style="border-radius: 0.3125em;
    box-shadow: 0 2px 4px 0 rgba(34,36,38,.12),0 2px 10px 0 rgba(34,36,38,.08);" 
    src="imgs/overview.png" width = "100%" alt=""/>
    <br>
    <div style="color:orange; border-bottom: 1px solid #d9d9d9;
    display: inline-block;
    color: #999;
    padding: 2px;">
  	</div>
</center>


## Code for Uni-FineParser
### Requirements
```
conda create -n unifineparser python=3.8 -y
conda activate unifineparser
pip install git+https://github.com/hassony2/torch_videovision
pip install -r requirements.txt
```

### Data Preperation

- The dataset and annotations of [FineDiving-HM](https://github.com/PKU-ICST-MIPL/FineParser_CVPR2024/tree/main) will be provided in our reply to your application.
- The data structure should be:
```
$DATASET_ROOT
├── FineDiving
|  ├── FINADivingWorldCup2021_Men3m_final_r1
|     ├── 0
|        ├── 00489.jpg
|        ...
|        └── 00592.jpg
|     ...
|     └── 11
|        ├── 14425.jpg
|        ...
|        └── 14542.jpg
|  ...
|  └── FullMenSynchronised10mPlatform_Tokyo2020Replays_2
|     ├── 0
|     ...
|     └── 16 
...

#ANNOTATION_ROOT
├── FineDiving
│   ├── fine-grained_annotation_aqa.pkl
│   ├── test_split.pkl
│   └── train_split.pkl
...
```

### Pretrain Model

Download the pretrained I3D backbone from the reposity [kinetics_i3d_pytorch](https://github.com/hassony2/kinetics_i3d_pytorch/blob/master/model/model_rgb.pth)

```
./Models/model_rgb.pth
```

### Training and Evaluation

```
# train and evaluate a model on FineDiving-HM
python launch.py
```

## Reference
```
@ARTICLE{10946879,
  author={Xu, Jinglin and Yin, Sibo and Peng, Yuxin},
  journal={IEEE Transactions on Pattern Analysis and Machine Intelligence}, 
  title={Human-Centric Fine-Grained Action Quality Assessment}, 
  year={2025},
  volume={47},
  number={8},
  pages={6242-6255},
  keywords={Semantics;Sports;Quality assessment;Annotations;Accuracy;Visualization;Transformers;Training;Encoding;Representation learning;Action quality assessment;human-centric foreground action;spatial-temporal action Parser;fine-grained understanding},
  doi={10.1109/TPAMI.2025.3556935}}
```