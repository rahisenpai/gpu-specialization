NVCC = nvcc
CXXFLAGS = -std=c++17
OPENCV_FLAGS = `pkg-config --cflags --libs opencv4`

TARGET = image_processor
SRC = src/main.cu src/sobel.cu src/image_io.cpp

all:
	$(NVCC) $(CXXFLAGS) $(SRC) -o $(TARGET) $(OPENCV_FLAGS)

clean:
	rm -f $(TARGET)
