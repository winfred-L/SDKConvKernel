// 需要把两个卷积算子的实现注释掉一个

// SDK算法的卷积算子
// 以并行窗口为粒度对输入进行划分
// 不涉及pooling操作,不考虑dilation和padding
// stride固定为1,此时window的步长是kernelDim
// 并行窗口大小暂时设定为卷积核大小+1
class ConvLowering : public OpRewritePattern<pim::ConvOp> {
public:
  explicit ConvLowering(MLIRContext *context)
      : OpRewritePattern(context){}
  using OpRewritePattern<pim::ConvOp>::OpRewritePattern;
  LogicalResult matchAndRewrite(pim::ConvOp op,
                                PatternRewriter &rewriter) const override {
    // im2col算法：
    // input_: (N * outH * outW, kernelDim * kernelDim * C) 
    // kernel_:(kernelDim * kerenelDim * C, F)
    // output_:(N * outH * outW, F)

    // SDK算法：
    // input_:         (N * windowsInOutRow * windowsInOutCol, windowDim * windowDim * C)
    // kernel_:        (windowDim * windowDim * C, kernelsInWindowRow * kernelsInWindowCol * F)
    // partial_output_:(N * windowsInOutRow * windowsInOutCol, kernelsInWindowRow * kernelsInWindowCol * F)
    // output_:        (N * outH * outW, F)

    Location loc = op.getLoc();
    auto input = op.getInput();
    auto kernelMat = op.getWeights();
    auto outputMat = op.getOutput();
    auto outRowDimValue = op.getOutRowDim();
    auto outColDimValue = op.getOutColDim();
    auto KernelDimValue = op.getKernelDim();
    // auto strideValue = op.getStride();
    int64_t outRowDim = dyn_cast<arith::ConstantOp>(outRowDimValue.getDefiningOp()).getValue().dyn_cast<mlir::IntegerAttr>().getValue().getSExtValue();
    int64_t outColDim = dyn_cast<arith::ConstantOp>(outColDimValue.getDefiningOp()).getValue().dyn_cast<mlir::IntegerAttr>().getValue().getSExtValue();
    int64_t kernelDim = dyn_cast<arith::ConstantOp>(KernelDimValue.getDefiningOp()).getValue().dyn_cast<mlir::IntegerAttr>().getValue().getSExtValue();
    // int64_t stride = dyn_cast<arith::ConstantOp>(strideValue.getDefiningOp()).getValue().dyn_cast<mlir::IntegerAttr>().getValue().getSExtValue();
    MemRefType inputType = dyn_cast<MemRefType>(input.getType());
    ArrayRef<int64_t> inputShape = inputType.getShape();
    int64_t N = inputShape[0];
    int64_t C = inputShape[3];
    Type inputElemType = inputType.getElementType();
    ArrayRef<int64_t> kernelMatShape = kernelMat.getShape();
    int64_t F = kernelMatShape[1];

    // constants
    Value _stride = rewriter.create<arith::ConstantIndexOp>(loc, stride);
    Value _windowDim = rewriter.create<arith::ConstantIndexOp>(loc, windowDim);
    Value _kernelDim = rewriter.create<arith::ConstantIndexOp>(loc, kernelDim);
    Value _C = rewriter.create<arith::ConstantIndexOp>(loc, C);
    Value _F = rewriter.create<arith::ConstantIndexOp>(loc, F);
    Value _kernelsInWindowRow = rewriter.create<arith::ConstantIndexOp>(loc, kernelsInWindowRow);
    Value _kernelsInWindowCol = rewriter.create<arith::ConstantIndexOp>(loc, kernelsInWindowCol);
    Value _windowsInOutRow = rewriter.create<arith::ConstantIndexOp>(loc, windowsInOutRow);
    Value _windowsInOutCol = rewriter.create<arith::ConstantIndexOp>(loc, windowsInOutCol);
    Value _outRowDim = rewriter.create<arith::ConstantIndexOp>(loc, outRowDim);
    Value _outColDim = rewriter.create<arith::ConstantIndexOp>(loc, outColDim);

    /***** 计算并行窗口相关参数(此处需要stride=1) *****/
    int64_t windowDim = kernelDim + 1;
    int64_t kernelsInWindowRow = 2;
    int64_t kernelsInWindowCol = 2;
    int64_t kernelsInOutRow = outRowDim - kernelDim + 1;
    int64_t kernelsInOutCol = outColDim - kernelDim + 1；
    int64_t windowsInOutRow = kernelsInOutRow / kernelsInWindowRow;
    int64_t windowsInOutCol = kernelsInOutCol / kernelsInWindowCol;


    /***** 转换原卷积核矩阵 *****/
    // 申请windowMat存储空间
    // (kernelDim * kerenelDim * C, F) -> (windowDim * windowDim * C, kernelsInWindowRow * kernelsInWindowCol * F)
    SmallVector<int64_t> memRefShape = {windowDim * windowDim * C, kernelsInWindowRow * kernelsInWindowCol * F};
    MemRefType windowMatType = MemRefType::get(memRefShape, inputElemType);
    Value windowMat = rewriter.create<memref::AllocOp>(loc, windowMatType);
    // 初始化为0
    // Use a nested loop to set each element to zero
    auto rank = windowMatType.getRank();
    SmallVector<Value, 4> loopIvs(rank); // To hold loop induction variables for nested loops
    // Initialize each dimension
    Value zeroVal = rewriter.create<arith::ConstantOp>(loc, rewriter.getZeroAttr(inputElemType));
    for (int i = 0; i < rank; ++i) {
        auto lowerBound = rewriter.create<arith::ConstantIndexOp>(loc, 0);
        auto upperBound = rewriter.create<arith::ConstantIndexOp>(loc, memRefShape[i]);
        auto step = rewriter.create<arith::ConstantIndexOp>(loc, 1);

        auto loop = rewriter.create<scf::ForOp>(loc, lowerBound, upperBound, step,
            [&](OpBuilder &b, Location loc, Value iv, ValueRange) {
                loopIvs[i] = iv; // Capture the induction variable at the current depth
                if (i == rank - 1) { // Inside the innermost loop
                    b.create<memref::StoreOp>(loc, zeroVal, windowMat, loopIvs);
                } else {
                    b.createBlock(&b.getRegion()); // Prepare for the next level of nesting
                }
            });

        rewriter.setInsertionPointToStart(loop.getBody());
    }

    /* 将kernelMat写入windowMat对应位置
     * [pseudo code]
     * for kinwrow in kernelsInWindowRow:
     *   for kinwcol in kernelsInWindowCol:
     *     for krow in kernelDim:
     *       for kcol in kernelDim:
     *         for c in C:
     *           for f in F:
     *             pwrow = kinwrow * stride + krow
     *             pwcol = kinwcol * stride + kcol
     *             windowMat[pwrow * windowDim * C + pwcol * C + c][kinwrow * kernelsInWindowCol * F + kinwcol * F + f]
     *               = kernelMat[krow * kerenelDim * C + kcol * C + c][f]
     * 
     */
    // 设置各遍历变量
    Value lowerBound = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value step = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    Operation *loopOp = nullptr;
    // for kinwrow in kernelsInWindowRow
    Value upperBound = rewriter.create<arith::ConstantIndexOp>(loc, kernelsInWindowRow);
    auto loop = rewriter.create<scf::ForOp>(loc, lowerBound, upperBound, step);
    Value _kinwrow = loop.getInductionVar();
    loopOp = loop.getOperation();
    rewriter.setInsertionPointToStart(loop.getBody());
    // for kinwcol in kernelsInWindowCol
    upperBound = rewriter.create<arith::ConstantIndexOp>(loc, kernelsInWindowCol);
    loop = rewriter.create<scf::ForOp>(loc, lowerBound, upperBound, step);
    Value _kinwcol = loop.getInductionVar();
    rewriter.setInsertionPointToStart(loop.getBody());
    // for krow in kernelDim
    upperBound = rewriter.create<arith::ConstantIndexOp>(loc, kernelDim);
    loop = rewriter.create<scf::ForOp>(loc, lowerBound, upperBound, step);
    Value _krow = loop.getInductionVar();
    rewriter.setInsertionPointToStart(loop.getBody());
    // for kcol in kernelDim
    upperBound = rewriter.create<arith::ConstantIndexOp>(loc, kernelDim);
    loop = rewriter.create<scf::ForOp>(loc, lowerBound, upperBound, step);
    Value _kcol = loop.getInductionVar();
    rewriter.setInsertionPointToStart(loop.getBody());
    // for c in C
    upperBound = rewriter.create<arith::ConstantIndexOp>(loc, C);
    loop = rewriter.create<scf::ForOp>(loc, lowerBound, upperBound, step);
    Value _c = loop.getInductionVar();
    rewriter.setInsertionPointToStart(loop.getBody());
    // for f in F
    upperBound = rewriter.create<arith::ConstantIndexOp>(loc, F);
    loop = rewriter.create<scf::ForOp>(loc, lowerBound, upperBound, step);
    Value _f = loop.getInductionVar();
    rewriter.setInsertionPointToStart(loop.getBody());

    // 赋值windowMat
    // pwrow = kinwrow * stride + krow
    Value _pwrow = rewriter.create<arith::MulIOp>(loc, _kinwrow, _stride);
    _pwrow = rewriter.create<arith::AddIOp>(loc, _pwrow, _krow);
    // pwcol = kinwcol * stride + kcol
    Value _pwcol = rewriter.create<arith::MulIOp>(loc, _kinwcol, _stride);
    _pwcol = rewriter.create<arith::AddIOp>(loc, _pwcol, _kcol);
    // windowMat_index0 = pwrow * windowDim * C + pwcol * C + c
    Value _tmp0 = rewriter.create<arith::MulIOp>(loc, _pwrow, _windowDim);
    _tmp0 = rewriter.create<arith::MulIOp>(loc, _tmp0, _C);
    Value _tmp1 = rewriter.create<arith::MulIOp>(loc, _pwcol, _C);
    Value _windowMat_index0 = rewriter.create<arith::AddIOp>(loc, _tmp0, _tmp1);
    _windowMat_index0 = rewriter.create<arith::AddIOp>(loc, _windowMat_index0, _c);
    // windowMat_index1 = kinwrow * kernelsInWindowCol * F + kinwcol * F + f
    Value _tmp2 = rewriter.create<arith::MulIOp>(loc, _kinwrow, _kernelsInWindowCol);
    _tmp2 = rewriter.create<arith::MulIOp>(loc, _tmp2, _F);
    Value _tmp3 = rewriter.create<arith::MulIOp>(loc, _kinwcol, _F);
    Value _windowMat_index1 = rewriter.create<arith::AddIOp>(loc, _tmp2, _tmp3);
    _windowMat_index1 = rewriter.create<arith::AddIOp>(loc, _windowMat_index1, _f);
    // windowMat_index = [windowMat_index0][windowMat_index1]
    SmallVector<Value, 2> _windowMat_index = {_windowMat_index0, _windowMat_index1};
    // kernelMat_index0 = krow * kerenelDim * C + kcol * C + c
    Value _tmp4 = rewriter.create<arith::MulIOp>(loc, _krow, _kernelDim);
    _tmp4 = rewriter.create<arith::MulIOp>(loc, _tmp4, _C);
    Value _tmp5 = rewriter.create<arith::MulIOp>(loc, _kcol, _C);
    Value _kernelMat_index0 = rewriter.create<arith::AddIOp>(loc, _tmp4, _tmp5);
    _kernelMat_index0 = rewriter.create<arith::AddIOp>(loc, _kernelMat_index0, _c);
    // kernelMat_index = [kernelMat_index0][f]
    SmallVector<Value, 2> _kernelMat_index = {_kernelMat_index0, _f};
    // windowMat[windowMat_index] = kernelMat[kernelMat_index]
    Value _tmp6 = rewriter.create<memref::LoadOp>(loc, kernelMat, _kernelMat_index);
    rewriter.create<memref::StoreOp>(loc, _tmp6, windowMat, _windowMat_index);
    // end for
    rewriter.setInsertionPointAfter(loopOp);

    /*****  *****/


    /***** 以并行窗口为粒度进行计算 *****/
    // input_:         (N * windowsInOutRow * windowsInOutCol, windowDim * windowDim * C)
    // kernel_:        (windowDim * windowDim * C, kernelsInWindowRow * kernelsInWindowCol * F)
    // tmp_output_:    (N * windowsInOutRow * windowsInOutCol, kernelsInWindowRow * kernelsInWindowCol * F)
    // output_:        (N * outH * outW, F)
    /**
     * [pseudo code]
     * allocate outputMat
     * for n in N:
     *   for winorow in windowsInOutRow:
     *     for winocol in windowsInOutCol:
     *       set inputMat (for each pixel in window)
     *       do mul
     *       write partial outputMat
     * 
     */
    // 申请输出矩阵空间
    SmallVector<int64_t> memRefShape = {N * outRowDim * outColDim, F};
    MemRefType outputMatType = MemRefType::get(memRefShape, inputElemType);
    Value outputMat = rewriter.create<memref::AllocOp>(loc, outputMatType);
    // 申请输入矩阵空间
    SmallVector<int64_t> memRefShape = {N * windowsInOutRow * windowsInOutCol, windowDim * windowDim * C};
    MemRefType inputMatType = MemRefType::get(memRefShape, inputElemType);
    Value inputMat = rewriter.create<memref::AllocOp>(loc, inputMatType);
    // 申请临时输出矩阵
    SmallVector<int64_t> memRefShape = {N * windowsInOutRow * windowsInOutCol, kernelsInWindowRow * kernelsInWindowCol * F};
    MemRefType tmpoutputMatType = MemRefType::get(memRefShape, inputElemType);
    Value tmpoutputMat = rewriter.create<memref::AllocOp>(loc, tmpoutputMatType);

    // 设置外层各遍历变量
    Value lowerBound = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value step = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    Operation *loopOp1 = nullptr;
    // for n in N
    Value upperBound = rewriter.create<arith::ConstantIndexOp>(loc, N);
    auto loop = rewriter.create<scf::ForOp>(loc, lowerBound, upperBound, step);
    Value _n = loop.getInductionVar();
    loopOp1 = loop.getOperation();
    rewriter.setInsertionPointToStart(loop.getBody());
    // for winorow in windowsInOutRow
    upperBound = rewriter.create<arith::ConstantIndexOp>(loc, windowsInOutRow);
    loop = rewriter.create<scf::ForOp>(loc, lowerBound, upperBound, step);
    Value _winorow = loop.getInductionVar();
    rewriter.setInsertionPointToStart(loop.getBody());
    // for winocol in windowsInOutCol
    upperBound = rewriter.create<arith::ConstantIndexOp>(loc, windowsInOutCol);
    loop = rewriter.create<scf::ForOp>(loc, lowerBound, upperBound, step);
    Value _winocol = loop.getInductionVar();
    rewriter.setInsertionPointToStart(loop.getBody());

    // 设置内层各遍历变量
    Value lowerBound = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value step = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    Operation *loopOp2 = nullptr;
    // for wrow in windowDim
    Value upperBound = rewriter.create<arith::ConstantIndexOp>(loc, windowDim);
    auto loop = rewriter.create<scf::ForOp>(loc, lowerBound, upperBound, step);
    Value _wrow = loop.getInductionVar();
    loopOp2 = loop.getOperation();
    rewriter.setInsertionPointToStart(loop.getBody());
    // for wcol in windowDim
    upperBound = rewriter.create<arith::ConstantIndexOp>(loc, windowDim);
    loop = rewriter.create<scf::ForOp>(loc, lowerBound, upperBound, step);
    Value _wcol = loop.getInductionVar();
    rewriter.setInsertionPointToStart(loop.getBody());
    // for c in C
    upperBound = rewriter.create<arith::ConstantIndexOp>(loc, C);
    loop = rewriter.create<scf::ForOp>(loc, lowerBound, upperBound, step);
    Value _c = loop.getInductionVar();
    rewriter.setInsertionPointToStart(loop.getBody());

    // 设置输入矩阵
    // inputMat[n * windowsInOutRow * windowsInOutCol + winorow * windowsInOutCol + winocol][wrow * windowDim * C + wcol * C + c]
    // = input[n][h_in][w_in][c]
    
    // inputMat_index0 = n * windowsInOutRow * windowsInOutCol + winorow * windowsInOutCol + winocol
    Value _tmp0 = rewriter.create<arith::MulIOp>(loc, _n, _windowsInOutRow);
    _tmp0 = rewriter.create<arith::MulIOp>(loc, _tmp0, _windowsInOutCol);
    Value _tmp1 = rewriter.create<arith::MulIOp>(loc, _winorow, _windowsInOutCol);
    Value _inputMat_index0 = rewriter.create<arith::AddIOp>(loc, _tmp0, _tmp1);
    _inputMat_index0 = rewriter.create<arith::AddIOp>(loc, _inputMat_index0, _winocol);
    // inputMat_index1 = wrow * windowDim * C + wcol * C + c
    Value _tmp2 = rewriter.create<arith::MulIOp>(loc, _wrow, _windowDim);
    _tmp2 = rewriter.create<arith::MulIOp>(loc, _tmp2, _C);
    Value _tmp3 = rewriter.create<arith::MulIOp>(loc, _wcol, _C);
    Value _inputMat_index1 = rewriter.create<arith::AddIOp>(loc, _tmp2, _tmp3);
    _inputMat_index1 = rewriter.create<arith::AddIOp>(loc, _inputMat_index1, _c);
    // inputMat_index = [inputMat_index0][inputMat_index1]
    SmallVector<Value, 2> _inputMat_index = {_inputMat_index0, _inputMat_index1};
    // h_in = winorow * windowDim + wrow
    Value _h_in = rewriter.create<arith::MulIOp>(loc, _winorow, _windowDim);
    _h_in = rewriter.create<arith::AddIOp>(loc, _h_in, _wrow);
    // w_in = winocol * windowDim + wcol
    Value _w_in = rewriter.create<arith::MulIOp>(loc, _winocol, _windowDim);
    _w_in = rewriter.create<arith::AddIOp>(loc, _w_in, _wcol);
    // input_index = [n][h_in][w_in][c]
    SmallVector<Value, 4> _input_index = {_n, _h_in, _w_in, _c};
    // inputMat[inputMat_index] = input[input_index]
    Value _tmp4 = rewriter.create<memref::LoadOp>(loc, input, _input_index);
    rewriter.create<memref::StoreOp>(loc, _tmp4, inputMat, _inputMat_index);
    rewriter.setInsertionPointAfter(loopOp2);

    // 计算乘法
    rewriter.create<pim::MatmulOp>(loc, inputMat, windowMat, tmpoutputMat);

    // 保存输出矩阵
    // tmp_output_:    (N * windowsInOutRow * windowsInOutCol, kernelsInWindowRow * kernelsInWindowCol * F)
    // output_:        (N * outH * outW, F)

    Value lowerBound = rewriter.create<arith::ConstantIndexOp>(loc, 0);
    Value step = rewriter.create<arith::ConstantIndexOp>(loc, 1);
    Operation *loopOp3 = nullptr;
    // for kinwrow in kernelsInWindowRow
    Value upperBound = rewriter.create<arith::ConstantIndexOp>(loc, kernelsInWindowRow);
    auto loop = rewriter.create<scf::ForOp>(loc, lowerBound, upperBound, step);
    Value _kinwrow = loop.getInductionVar();
    loopOp2 = loop.getOperation();
    rewriter.setInsertionPointToStart(loop.getBody());
    // for kinwcol in kernelsInWindowCol
    upperBound = rewriter.create<arith::ConstantIndexOp>(loc, kernelsInWindowCol);
    loop = rewriter.create<scf::ForOp>(loc, lowerBound, upperBound, step);
    Value _kinwcol = loop.getInductionVar();
    rewriter.setInsertionPointToStart(loop.getBody());
    // for f in F
    upperBound = rewriter.create<arith::ConstantIndexOp>(loc, F);
    loop = rewriter.create<scf::ForOp>(loc, lowerBound, upperBound, step);
    Value _f = loop.getInductionVar();
    rewriter.setInsertionPointToStart(loop.getBody());

    // tmpoutputMat_index0 = n * windowsInOutRow * windowsInOutCol + _winorow * windowsInOutCol + _winocol
    Value _tmp0 = rewriter.create<arith::MulIOp>(loc, _n, _windowsInOutRow);
    _tmp0 = rewriter.create<arith::MulIOp>(loc, _tmp0, _windowsInOutCol);
    Value _tmp1 = rewriter.create<arith::MulIOp>(loc, _winorow, _windowsInOutCol);
    Value _tmpoutputMat_index0 = rewriter.create<arith::AddIOp>(loc, _tmp0, _tmp1);
    _tmpoutputMat_index0 = rewriter.create<arith::AddIOp>(loc, _tmpoutputMat_index0, _winocol);
    // tmpoutputMat_index1 = _kinwrow * kernelsInWindowCol * F + _kinwcol * F + f
    Value _tmp2 = rewriter.create<arith::MulIOp>(loc, _kinwrow, _kernelsInWindowCol);
    _tmp2 = rewriter.create<arith::MulIOp>(loc, _tmp2, _F);
    Value _tmp3 = rewriter.create<arith::MulIOp>(loc, _kinwcol, _F);
    Value _tmpoutputMat_index1 = rewriter.create<arith::AddIOp>(loc, _tmp2, _tmp3);
    _tmpoutputMat_index1 = rewriter.create<arith::AddIOp>(loc, _tmpoutputMat_index1, _f);
    // tmpoutputMat_index = [tmpoutputMat_index0][tmpoutputMat_index1]
    SmallVector<Value, 2> _tmpoutputMat_index = {_tmpoutputMat_index0, _tmpoutputMat_index1};
    // outH = winorow * kernelsInWindowRow + kinwrow
    Value _outH = rewriter.create<arith::MulIOp>(loc, _winorow, _kernelsInWindowRow);
    _outH = rewriter.create<arith::AddIOp>(loc, _outH, _kinwrow);
    // outW = winocol * kernelsInWindowCol + kinwcol
    Value _outW = rewriter.create<arith::MulIOp>(loc, _winocol, _kernelsInWindowCol);
    _outW = rewriter.create<arith::AddIOp>(loc, _outW, _kinwcol);
    // outputMat_index0 = n * outRowDim * outColDim + outH * outColDim + outW
    Value _tmp4 = rewriter.create<arith::MulIOp>(loc, _n, _outRowDim);
    _tmp4 = rewriter.create<arith::MulIOp>(loc, _tmp4, _outColDim);
    Value _tmp5 = rewriter.create<arith::MulIOp>(loc, _outH, _outColDim);
    Value _outputMat_index0 = rewriter.create<arith::AddIOp>(loc, _tmp4, _tmp5);
    _outputMat_index0 = rewriter.create<arith::AddIOp>(loc, _outputMat_index0, _outW);
    // outputMat_index = [outputMat_index0][f]
    SmallVector<Value, 2> _outputMat_index = {_outputMat_index0, _f};
    // outputMat[outputMat_index0][f] = tmpoutputMat[tmpoutputMat_index0][tmpoutputMat_index1]
    Value _tmp6 = rewriter.create<memref::LoadOp>(loc, tmpoutputMat, _tmpoutputMat_index);
    rewriter.create<memref::StoreOp>(loc, _tmp6, outputMat, _outputMat_index);
    // end for
    rewriter.setInsertionPointAfter(loopOp3);
    rewriter.setInsertionPointAfter(loopOp1);


    /***** 返回 *****/
    rewriter.eraseOp(op);
    return success();
  }
};