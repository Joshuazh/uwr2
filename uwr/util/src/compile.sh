#c++ -O3 -Wall -shared -std=c++11 -fPIC $(python3 -m pybind11 --includes) c_util.cc -o c_util$(python3-config --extension-suffix)
c++ -O3 -fvisibility=hidden -Wall -shared -fPIC $(python3 -m pybind11 --includes) c_util.cc -o c_util$(python3-config --extension-suffix)
echo "copy to .."
cp  c_util$(python3-config --extension-suffix)  ../
