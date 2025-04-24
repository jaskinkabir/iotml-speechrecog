This was a purely convolutional model. I
thought it would be faster but it was not.
After doing the math I see that in terms of
MACs it's the same as flattening the
convolutional output, average pooling, and the using a dense layer.

The model has fewer parameters than the
original gradual network and uses more MACs.
So it was not an improvement.

# Flatten to Dense
- 2x2x32 input feature map
- 12 output classes
- Input length = 2 * 2 * 32 = 128
- Params:
    - 12 * (input_length+1)
    - (128+1) * 12 = 1548
- MACs:
    - 12 * input_length
    - 12 * 128 = 1536


# Global Pool to Dense
- 2x2x32 input feature map
- 12 output classes
- Params:
    - (32+1) * 12 = 396
- MACs:
    - 32 * 12 = 384

# 1x1 Conv to Pool
- 2x2x32 input feature map
- 12 output classes
- Params:
    - (32+1) * 12 = 396
- MACs:
    - $D_{IN}W_{F}H_{F}D_{OUT}W_{OUT}H_{OUT}$
    - 32 * 12 * channel_shape
    - 32 * 12 * 2*2 = 1536
    - MACs are lower when pixel count is below number of classes
