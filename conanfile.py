from conan import ConanFile
from conan.errors import ConanInvalidConfiguration
from conan.tools.build import check_min_cppstd
from conan.tools.cmake import CMake, CMakeDeps, CMakeToolchain, cmake_layout
from conan.tools.env import VirtualBuildEnv


class CoreInferConan(ConanFile):
    name = "coreinfer"
    version = "0.1.0"
    package_type = "library"

    license = "MIT"
    description = "Core inference runtime playground"
    url = "https://github.com/alany-dev/CoreInfer"
    topics = ("inference", "runtime", "llm")

    settings = "os", "arch", "compiler", "build_type"
    options = {
        "shared": [True, False],
        "fPIC": [True, False],
        "build_tests": [True, False],
        "enable_cpu": [True, False],
        "enable_cuda": [True, False],
    }
    default_options = {
        "shared": False,
        "fPIC": True,
        "build_tests": False,
        "enable_cpu": True,
        "enable_cuda": False,
    }

    exports_sources = (
        "CMakeLists.txt",
        "README.md",
        "cmake/*",
        "cmake/**/*",
        "include/*",
        "include/**/*",
        "src/*",
        "src/**/*",
        "tests/*",
        "tests/**/*",
    )

    @staticmethod
    def _build_backend(enable_cuda):
        return "cuda" if enable_cuda else "cpu"

    def config_options(self):
        if self.settings.os == "Windows":
            self.options.rm_safe("fPIC")

    def configure(self):
        if self.options.shared:
            self.options.rm_safe("fPIC")

    def layout(self):
        self.build_backend = self._build_backend(bool(self.options.enable_cuda))
        self.folders.build_folder_vars = ["self.build_backend", "settings.build_type"]
        cmake_layout(self, generator="Ninja")

    def validate(self):
        check_min_cppstd(self, "23")
        if not self.options.enable_cpu and not self.options.enable_cuda:
            raise ConanInvalidConfiguration("At least one backend must be enabled.")

    def requirements(self):
        if self.options.build_tests:
            self.test_requires("gtest/1.14.0")

    def build_requirements(self):
        self.tool_requires("cmake/4.1.2")
        self.tool_requires("ninja/1.13.2")

    def generate(self):
        deps = CMakeDeps(self)
        deps.generate()

        env = VirtualBuildEnv(self)
        env.generate()

        tc = CMakeToolchain(self, generator="Ninja")
        tc.cache_variables["BUILD_SHARED_LIBS"] = bool(self.options.shared)
        tc.cache_variables["BACKEND_CPU"] = bool(self.options.enable_cpu)
        tc.cache_variables["BACKEND_CUDA"] = bool(self.options.enable_cuda)
        tc.cache_variables["BUILD_TEST"] = bool(self.options.build_tests)
        tc.cache_variables["CMAKE_EXPORT_COMPILE_COMMANDS"] = True
        tc.cache_variables["CMAKE_CUDA_STANDARD"] = "20"
        tc.cache_variables["CMAKE_CUDA_STANDARD_REQUIRED"] = True
        tc.cache_variables["CMAKE_CUDA_EXTENSIONS"] = False
        tc.generate()

    def build(self):
        cmake = CMake(self)
        cmake.configure()
        cmake.build()

    def package(self):
        cmake = CMake(self)
        cmake.install()

    def package_info(self):
        self.cpp_info.libs = ["CoreInfer"]
        self.cpp_info.set_property("cmake_file_name", "CoreInfer")
        self.cpp_info.set_property("cmake_target_name", "CoreInfer::CoreInfer")
