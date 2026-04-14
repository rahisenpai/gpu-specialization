#include <opencv2/opencv.hpp>
#include <string>

cv::Mat loadGrayscale(const std::string& path) {
    cv::Mat img = cv::imread(path, cv::IMREAD_GRAYSCALE);
    if (img.empty()) {
        throw std::runtime_error("Failed to load image: " + path);
    }
    return img;
}

void saveImage(const std::string& path, const cv::Mat& img) {
    cv::imwrite(path, img);
}
