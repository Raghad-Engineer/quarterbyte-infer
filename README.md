# quarterbyte-infer

Symmetric `INT8` quantized linear + `ReLU` neural inference engine written in pure C++20 with zero external dependencies.

## Why Quarter-Byte?
Storing neural network weights as signed 8-bit integers (`int8_t`) instead of 32-bit floats (`float`) reduces weight memory footprint from 4 bytes to 1 byte per parameter (**75% RAM reduction**) while preserving output fidelity against an `FP32` reference pass.

## Repository Structure
```text
quarterbyte-infer/
├── src/
│   └── main.cpp
├── CMakeLists.txt
├── LICENSE
├── .gitignore
└── README.md
```

## Build & Run

### Using g++
```bash
g++ -std=c++20 -O2 src/main.cpp -o quarterbyte_infer
./quarterbyte_infer
```

### Using CMake
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/quarterbyte_infer
```

## Sample Output
```text
Neuron 0 | FP32: 1.2125 | INT8: 1.2159 | AbsErr: 0.0034
Neuron 1 | FP32: 0.0000 | INT8: 0.0000 | AbsErr: 0.0000
Neuron 2 | FP32: 0.3605 | INT8: 0.3600 | AbsErr: 0.0005
Weight RAM saved: 48B -> 12B (75% reduction)
```

## License
Released under the [MIT License](LICENSE).
