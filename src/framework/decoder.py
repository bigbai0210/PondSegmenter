class Decoder:
    def decode_for_val(self, outputs):
        """针对批量样本的解码算法。
        在不计较性能的条件下，此方法可复用decode_for_test方法，将输出打散成单个样本样本输出，再分别解码。
        以上做法势必影响解码效率，故若想提高计算资源利用率，有必要编写基于torch（而非numpy）的向量化解码算法。
        """
        return [
            self.decode_for_test([_.unsqueeze(0).cpu().numpy() for _ in output])
            for output in zip(*outputs)
        ]

    def decode_for_test(self, output):
        """针对单个样本推理结果的解码的算法，具有确定性和唯一性，
        通常是由一个或多个无参函数映射构成的一套操作。例如：

            1.center-net的热图极值点选取;

            2.目标检测中的bbox解码

            3.车道线检测、人体关键点检测中的关键点位置解码

            4.分类模型头部的argmax取类别索引操作
            等等

        :param output:
            单个样本的模型推理输出
        :return:解码结果
            未经后处理算法做进一步处理的原始结果，算法的输出可能未必与原始标注性质相同
        """
        raise NotImplementedError

    def post_process(self, result_decoded):
        """后处理算法，不同于解码算法，后处理算法具有非唯一性：
        针对同一个输入结果，可采用不同的处理策略，产生性质均与原始标注相同，但精度未必相同的结果。
        通常后处理算法的开发和优化应当属于感知融合的任务范畴。例如：

            1.目标见测的nms算法，是独立于anchor based检测器模型的算法

            2.车道线聚类算法是基于车道线检测模型解码输出的带有属性的关键点进行操作的，
            操作包括关键点聚类、去噪、拟合等，这一任务同车道线模型的构建工作关系较远。

            3.人脸68个关键点回归的结果可以直接对接到一个人脸位姿回归算法，产生三个位姿角，
            这个任务同人脸关键点位置回归的模型也只有上下游的关系而已。
        """
        raise NotImplementedError
