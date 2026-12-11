#include <cstdio>
#include <cstdlib>

#include <gem5/m5ops.h>
#include <net.h>

int main(int argc, char **argv)
{
    if (argc != 6) {
        std::fprintf(stderr, "Usage: inference PARAM WEIGHTS INPUT INPUT_BLOB OUTPUT_BLOB\n");
        return EXIT_FAILURE;
    }
    ncnn::Net net;
    net.opt.num_threads = 1;
    net.opt.use_vulkan_compute = false;
    net.opt.use_fp16_storage = false;
    net.opt.use_fp16_packed = false;
    net.opt.use_fp16_arithmetic = false;
    net.opt.use_bf16_storage = false;
    if (net.load_param(argv[1]) != 0 || net.load_model(argv[2]) != 0) {
        std::fprintf(stderr, "Could not load ncnn model\n");
        return EXIT_FAILURE;
    }

    constexpr int side = 64;
    ncnn::Mat input(side, side, 3);
    std::FILE *file = std::fopen(argv[3], "rb");
    if (!file || input.empty()) {
        std::fprintf(stderr, "Could not open input or allocate its tensor\n");
        return EXIT_FAILURE;
    }
    for (int c = 0; c < 3; ++c) {
        float *channel = input.channel(c);
        if (std::fread(channel, sizeof(float), side * side, file) != side * side) {
            std::fprintf(stderr, "Incomplete input tensor\n");
            return EXIT_FAILURE;
        }
    }
    std::fclose(file);

    ncnn::Extractor extractor = net.create_extractor();
    if (extractor.input(argv[4], input) != 0) {
        std::fprintf(stderr, "Could not bind model input\n");
        return EXIT_FAILURE;
    }
    ncnn::Mat output;
    m5_reset_stats(0, 0);
    const int status = extractor.extract(argv[5], output);
    m5_dump_stats(0, 0);
    if (status != 0 || output.dims != 1 || output.w * output.elempack != 7) {
        std::fprintf(stderr, "Inference did not return seven logits\n");
        return EXIT_FAILURE;
    }
    const float *logits = output;
    std::printf("BENCHMARK_LOGITS");
    for (int i = 0; i < 7; ++i) {
        std::printf(" %.9g", logits[i]);
    }
    std::putchar('\n');
    return EXIT_SUCCESS;
}
