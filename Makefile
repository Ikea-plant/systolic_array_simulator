CXX := clang++
CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -pedantic
TESTFLAGS := -std=c++20 -O2 -Wall -Wextra -pedantic

TARGET := systolic_sim
TEST_TARGET := test_systolic_sim
HDR := systolic_sim.hpp

.PHONY: all test clean

all: $(TARGET)

$(TARGET): systolic_sim.cpp $(HDR)
	$(CXX) $(CXXFLAGS) systolic_sim.cpp -o $(TARGET)

$(TEST_TARGET): test_systolic_sim.cpp $(HDR)
	$(CXX) $(TESTFLAGS) test_systolic_sim.cpp -o $(TEST_TARGET)

test: $(TEST_TARGET)
	./$(TEST_TARGET)

clean:
	rm -f $(TARGET) $(TEST_TARGET) results.csv