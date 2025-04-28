
# Gradually Connected Feature Maps
- Depthwise Separable->Grouped->Full
- Allows for performance benefits from dws and grouped convolutions
- Keeps full connection between feature maps

# GWAP-Large-nosm
- Started with batch size 64, LR=5e-4, dropout 0.15
- After 76 epochs, hit 79.8% accuracy
- switched to batch size 128, LR=1e-4, dropout 0.2

# Pooling Vs. Flattening
- Pooling shrinks each channel to a single value
- Flattening keeps all values in each channel
## MACs Analysis:
### Flatten to Dense
- 2x2x32 input feature map
- 12 output classes
- Input length = 2 * 2 * 32 = 128
- Params:
    - 12 * (input_length+1)
    - (128+1) * 12 = 1548
- MACs:
    - 12 * input_length
    - 12 * 128 = 1536
### Global Max Pool to Dense
- 2x2x32 input feature map
- 12 output classes
- Params:
    - (32+1) * 12 = 396
- MACs:
    - 32 * 12 = 384
### Global Average Pool to Dense
- 2x2x32 input feature map
- 12 output classes
- Params:
    - (32+1) * 12 = 396
- MACs:
    - Average Pooling: 2*2*32 = 128
    - Dense Layer: 32 * 12 = 384
    - Total: 128 + 384 = 512
### Global Weighted Pool to Dense
- 2x2x32 input feature map
- 12 output classes
- Params:
    - (32+1) * 12 = 396
    - 2*2*32 = 128
- MACs:
    - Pooling: 2*2*32 = 128
    - Dense Layer: 32 * 12 = 384
    - Total: 128 + 384 = 512
### Analysis
- Global Max Pooling is the most efficient in terms of MACs
    - It is weightless and MACless
    - However it discards information from the feature maps
- Global Average Pooling uses more MACs but keeps more information
    - It is not weightless but is MACless
    - It is more efficient than flattening to dense
- Global Weighted Pooling
    - Same as Global Average Pooling in terms of MACs
    - Requires more parameters but is more flexible 

# GWeP vs GWAP
- Pooling does not have to be an average
- Allows more flexibility in the pooling operation
- GWAP performed worse than GWeP
- After 150 epochs, GWAP hit 75.1% accuracy on Google Speech Commands
- GWeP hit 81.19% after 100 epochs
