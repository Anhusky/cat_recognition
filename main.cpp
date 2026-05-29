#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <iostream>

#ifdef _WIN32
#include <windows.h>
#endif

using namespace cv;
using namespace std;
using namespace dnn;

int main()
{
    #ifdef _WIN32
    // 强制将当前控制台进程的输出编码设置为 UTF-8 (65001)
    SetConsoleOutputCP(CP_UTF8);
    // 同时设置输入编码（可选）
    SetConsoleCP(CP_UTF8);
    #endif

    // 读取模型
    Net net = readNet("yolov5s.onnx");

    // 读取图片
    Mat img = imread("cat.webp");

    if (img.empty())
    {
        cout << "图片读取失败" << endl;
        return -1;
    }

    // 保存原图尺寸
    int imgWidth = img.cols;
    int imgHeight = img.rows;

    // YOLO输入尺寸
    int inputWidth = 640;
    int inputHeight = 640;

    // 创建blob
    Mat blob;

    blobFromImage(
        img,
        blob,
        1.0 / 255.0,                        // *像素值归一化
        Size(inputWidth, inputHeight),      // *将图片调整为YOLO输入尺寸
        Scalar(),                           // *像素不需要均值化
        true,                               // *交换R和B通道
        false                               // *不裁剪图片
    );

    // 输入网络
    net.setInput(blob);

    // 推理
    vector<Mat> outputs;
    net.forward(outputs, net.getUnconnectedOutLayersNames());           // *获取输出层的名字并进行推理

    // 输出shape
    cout << "输出数量: " << outputs.size() << endl;
    cout << "输出维度: " << outputs[0].size << endl;

    Mat output = outputs[0];

    // 存储检测结果
    vector<int> classIds;
    vector<float> confidences;
    vector<Rect> boxes;
    vector<double> maxscores;

    // YOLOv5输出
    const int dimensions = 85;
    const int rows = 25200;

    float* data = (float*)output.data;

    for (int i = 0; i < rows; ++i)
    {
        float confidence = data[4];

        if (confidence >= 0.5)                          //*置信度过滤
        {
            // 类别分数
            Mat scores(1, 80, CV_32FC1, data + 5);          // *类别分数从data[5]开始，长度为80（COCO数据集的类别数量）* /

            Point classIdPoint;
            double maxClassScore;

            minMaxLoc(scores, 0, &maxClassScore, 0, &classIdPoint);

            //double finalScore = confidence * maxClassScore;

            // COCO数据集:
            // cat类别ID = 15
            if (classIdPoint.x == 15 && maxClassScore > 0.5)
            {
                float cx = data[0];
                float cy = data[1];
                float w = data[2];
                float h = data[3];

                int left = int((cx - 0.5 * w) * imgWidth / inputWidth);
                int top = int((cy - 0.5 * h) * imgHeight / inputHeight);
                int width = int(w * imgWidth / inputWidth);
                int height = int(h * imgHeight / inputHeight);

                
                classIds.push_back(classIdPoint.x);
                confidences.push_back((float)confidence);
                boxes.push_back(Rect(left, top, width, height));
                maxscores.push_back(maxClassScore);
            }
        //cout << classIdPoint.x << "  " << maxClassScore << endl; 
        }
        data += dimensions;
    }
    // NMS
    vector<int> indices;

    NMSBoxes(
        boxes,
        confidences,
        0.0,
        0.4,
        indices
    );

    for (auto &&idx : indices)
    {
        rectangle(                              //*在原图上绘制检测框* /
            img,
            boxes[idx],
            Scalar(0, 255, 0),
            3
        );
        
        string lable = cv::format("Cat %.2f %.2f",confidences[idx], maxscores[idx]);

        putText(
            img,
            lable,
            Point(
                boxes[idx].x,
                max(boxes[idx].y - 10, 40)
            ),
            FONT_HERSHEY_SIMPLEX,
            0.7,
            Scalar(0,255,0),
            2
        );

    }
    

    // 显示结果
    imshow("Cat Detection", img);

    waitKey(0);

    return 0;
    
}