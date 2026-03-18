/** 
 * input:  N H W C
 * kernel: H W C F
 * bias:   F
 * output: N H W F
 */
template<typename elementType>
void conv2d_sdk(
    const elementType* input, const elementType* kernel, elementType* output,
    uint32_t batchSize, uint32_t inputRowDim, uint32_t inputColDim, uint32_t inputChannel,
    uint32_t kernelRowDim, uint32_t kernelColDim, uint32_t outputChannel,
    uint32_t windowRowDim, uint32_t windowColDim, /* parallel window size >= kernel size */
    uint32_t strideRow = 1, uint32_t strideCol = 1,
    uint32_t paddingRow = 0, uint32_t paddingCol = 0,
    uint32_t dilationRow = 1, uint32_t dilationCol = 1,
    uint32_t groups = 1, const elementType* bias = nullptr) { //TODO: groups

    assert(windowRowDim >= kernelRowDim && "parallel window size < kernel size !");
    assert(windowColDim >= kernelColDim && "parallel window size < kernel size !");
    
    // get output size
    uint32_t outputRowDim = floor((inputRowDim + 2*paddingRow - dilationRow*(kernelRowDim-1) - 1)/strideRow + 1);
    uint32_t outputColDim = floor((inputColDim + 2*paddingCol - dilationCol*(kernelColDim-1) - 1)/strideCol + 1);
    // std::cout << outputRowDim << " " << outputColDim << std::endl; //debug

    // get number of kernels in parallel window
    uint32_t rowKernelsInWindow = floor((windowRowDim - dilationRow*(kernelRowDim-1) - 1)/strideRow + 1);
    uint32_t colKernelsInWindow = floor((windowColDim - dilationCol*(kernelColDim-1) - 1)/strideCol + 1);
    uint32_t kernelsInWindow = rowKernelsInWindow * colKernelsInWindow;
    // std::cout << rowKernelsInWindow << " " << colKernelsInWindow << std::endl; //debug

    // iterate for each output pixel (granularity is parallel window)
    for (uint32_t batch = 0; batch < batchSize; batch ++) {
        for (uint32_t outrow = 0; outrow < outputRowDim; outrow += rowKernelsInWindow) {
            for (uint32_t outcol = 0; outcol < outputColDim; outcol += colKernelsInWindow) {
                for (uint32_t outch = 0; outch < outputChannel; outch ++) { // TODO: output channel inside gevm
                    elementType outpixel = bias != nullptr ? bias[outch] : 0; // TODO: bias

                    // in each parallel window

                    // prepare for gevm
                    elementType* vector = new elementType[windowRowDim*windowColDim*inputChannel];  // xbar input
                    elementType* matrix = new elementType[windowRowDim*windowColDim*inputChannel*kernelsInWindow];  // xbar data
                    for(uint32_t i = 0; i < windowRowDim*windowColDim*inputChannel; i ++) vector[i]=0;
                    for(uint32_t i = 0; i < windowRowDim*windowColDim*inputChannel*kernelsInWindow; i ++) matrix[i]=0;
                    
                    // set parallel window input
                    uint32_t windowRowStartInputIndex = outrow * strideRow - paddingRow;
                    uint32_t windowColStartInputIndex = outcol * strideCol - paddingCol;
                    std::unordered_map<uint32_t, uint32_t> map; // used to lookup vector index for each kernel element
                    for (uint32_t i = 0; i < windowRowDim; i ++) {
                        for (uint32_t j = 0; j < windowColDim; j ++) {
                            for (uint32_t inch = 0; inch < inputChannel; inch ++) {
                                uint32_t inrow = windowRowStartInputIndex + i;
                                uint32_t incol = windowColStartInputIndex + j;
                                bool is_outside = inrow < 0 || inrow >= inputRowDim || incol < 0 || incol >= inputColDim;
                                uint32_t input_index = batch*inputRowDim*inputColDim*inputChannel + inrow*inputColDim*inputChannel + incol*inputChannel + inch;
                                elementType inpixel = is_outside ? 0 : input[input_index];
                                uint32_t vector_index = i*windowColDim*inputChannel + j*inputChannel + inch;
                                vector[vector_index] = inpixel;
                                map.insert({input_index, vector_index});
                            }
                        }
                    }

                    // set parallel window kernel mapping
                    for (uint32_t pwrow = 0; pwrow < rowKernelsInWindow; pwrow ++) {
                        for (uint32_t pwcol = 0; pwcol < colKernelsInWindow; pwcol ++) {
                            // check if kernel outside
                            if (outrow + pwrow >= outputRowDim || outcol + pwcol >= outputColDim) continue;
                            // iterate in each kernel
                            for (uint32_t krow = 0; krow < kernelRowDim; krow ++) {
                                for (uint32_t kcol = 0; kcol < kernelColDim; kcol ++) {
                                    for (uint32_t inch = 0; inch < inputChannel; inch ++) {
                                        uint32_t inrow = (outrow + pwrow) * strideRow + krow * dilationRow - paddingRow;
                                        uint32_t incol = (outcol + pwcol) * strideCol + kcol * dilationCol - paddingCol;
                                        bool is_outside = inrow < 0 || inrow >= inputRowDim || incol < 0 || incol >= inputColDim;
                                        uint32_t input_index = batch*inputRowDim*inputColDim*inputChannel + inrow*inputColDim*inputChannel + incol*inputChannel + inch;
                                        elementType weight = kernel[krow*kernelColDim*inputChannel*outputChannel + kcol*inputChannel*outputChannel + inch*outputChannel + outch];
                                        uint32_t weight_index = map[input_index];
                                        if(!is_outside)
                                            matrix[weight_index*kernelsInWindow + (pwrow*colKernelsInWindow + pwcol)] = weight;
                                    }
                                }
                            }
                        }
                    }

                    // do caculation
                    elementType* result = new elementType[kernelsInWindow];
                    uint32_t K = windowRowDim*windowColDim*inputChannel;
                    uint32_t N = kernelsInWindow;
                    gevm<elementType>(vector, matrix, result, K, N); // A[K] * B[K][N] = C[N]

                    // // debug
                    // for (uint32_t i = 0; i < K; i++){
                    //     printf("%4d : ", vector[i]);
                    //     for (uint32_t j = 0; j < N; j ++){
                    //         printf("%d ", matrix[i*N + j]);
                    //     }
                    //     printf("\n");
                    // }
                    // printf(" res : ");
                    // for (uint32_t i = 0; i < N; i++) printf("%d ", result[i]);
                    // printf("\n\n"); 
                    
                    // write output
                    for (uint32_t pwrow = 0; pwrow < rowKernelsInWindow; pwrow ++) {
                        for (uint32_t pwcol = 0; pwcol < colKernelsInWindow; pwcol ++) {
                            // check if kernel outside
                            if (outrow + pwrow >= outputRowDim || outcol + pwcol >= outputColDim) continue;
                            // write
                            output[batch*outputRowDim*outputColDim*outputChannel + (outrow+pwrow)*outputColDim*outputChannel + (outcol+pwcol)*outputChannel + outch]
                                = result[pwrow*colKernelsInWindow + pwcol];
                        }
                    }
                    
                }
            }
        }
    }
}