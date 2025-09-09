# Time-Series-Library-main

## Usage

1. Install Python 3.8. For convenience, execute the following command.

```
pip install -r requirements.txt
```

2. Prepare Data. You can obtain the well pre-processed datasets from [[Google Drive]](https://drive.google.com/drive/folders/13Cg1KYOlzM5C7K8gK8NfC-F3EYxkM3D2?usp=sharing), [[Tsinghua Cloud]](https://cloud.tsinghua.edu.cn/f/84fbc752d0e94980a610/), or [[Baidu Drive]](https://pan.baidu.com/s/1r3KhGd0Q9PJIUZdfEYoymg?pwd=i9iy), Then place the downloaded data in the folder`./dataset`.

3. Train and evaluate model.
```
# long-term forecast
bash ./scripts/long_term_forecast/data/FSformer_ETTh1.sh
```

4. Upsampling and Downsampling

In addition to the main training and evaluation scripts, we provide two Python utilities:

upsample.py
Used for upsampling the input data before prediction. This step increases the temporal resolution of the input series if needed.

downsample.py
Used for downsampling the prediction results after forecasting. This step reduces the resolution of the outputs to match the original data scale.
