## Quantization techniques 4 bits to 1 bits

### Direct quantization

This is a full 1-bit quantization directly done on the weights, without anything else. 

It resides in quantizers.py, function quantize_1bit

### ParetoQ baseline

ParetoQ is a QAT to retrain directly from 4 bits to 1 bit

### RelaxQAT work

RelaxQAT with ParetoQ scales and from 4 bits to 1 bits (original paper stops at 2 bits)

## Quantization techniques below 1 bits