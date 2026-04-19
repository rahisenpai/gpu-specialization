NVCC = nvcc
CXXFLAGS = -std=c++17 -O2

TARGET = signal_processor
SRC = src/main.cu src/kernels.cu

all:
	$(NVCC) $(CXXFLAGS) $(SRC) -o $(TARGET)

clean:
	rm -f $(TARGET)
