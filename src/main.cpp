#include <argparse/argparse.hpp>
#include <format>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>

#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include "tribase.h"
#include "utils.h"
using namespace tribase;
int main(int argc, char* argv[]) {
    argparse::ArgumentParser program("tribase");
    program.add_argument("--base_file").help("base file path").default_value(std::string("/home/wbh/cppwork/PDX1/benchmarks/datasets/fvecs/msong-420_base.fvecs"));
    program.add_argument("--query_file").help("query file path").default_value(std::string("/home/wbh/cppwork/PDX1/benchmarks/datasets/fvecs/msong-420_query.fvecs"));
    program.add_argument("--nlist").help("number of clusters").default_value(0ul).action([](const std::string& value) -> size_t { return std::stoul(value); });
    program.add_argument("--nprobe").help("number of clusters to search").default_value(1ul).action([](const std::string& value) -> size_t { return std::stoul(value); });
    program.add_argument("--k").help("number of nearest neighbors").default_value(100ul).action([](const std::string& value) -> size_t { return std::stoul(value); });
    program.add_argument("--opt_level").help("optimization level").default_value(OptLevel::OPT_ALL).action([](const std::string& value) -> OptLevel { return str2OptLevel(value); });
    program.add_argument("--output_file").help("output file path").default_value(std::string("../benchmarks/result/result.txt"));

    try {
        program.parse_args(argc, argv);
    } catch (const std::runtime_error& err) {
        std::cerr << err.what() << std::endl;
        std::cerr << program;
        return 1;
    }

    [[maybe_unused]] std::string base_file = program.get<std::string>("base_file");
    [[maybe_unused]] std::string query_file = program.get<std::string>("query_file");
    [[maybe_unused]] size_t nlist = program.get<size_t>("nlist");
    [[maybe_unused]] size_t nprobe = program.get<size_t>("nprobe");
    [[maybe_unused]] size_t k = program.get<size_t>("k");
    [[maybe_unused]] OptLevel opt_level = program.get<OptLevel>("opt_level");
    [[maybe_unused]] std::string output_file = program.get<std::string>("output_file");
    // 加载基础数据和查询数据
    auto [base, nb, d] = loadFvecs(base_file);
    auto [query, nq, _] = loadFvecs(query_file);
    // 自动设置nlist和nprobe
    if (nlist == 0) {
        nlist = static_cast<size_t>(std::sqrt(nb));
        nprobe = (nlist + 9) / 10;
    }
    // 创建tribase索引
    // Index index(d, nlist, nprobe, MetricType::METRIC_L2, OptLevel::OPT_SUBNN_IP);
    Index index(d, nlist, nprobe, MetricType::METRIC_L2, opt_level);
    std::unique_ptr<float[]> distances(new float[nq * k]);
    std::unique_ptr<idx_t[]> labels(new idx_t[nq * k]);
    // 训练和添加数据
    Stopwatch sw; // 计时器
    index.train(nb, base.get());// 训练索引
    std::cout << "train time: " << sw.elapsedSeconds(true) << "s" << std::endl;
    index.add(nb, base.get());// 添加数据
    std::cout << "add time: " << sw.elapsedSeconds(true) << "s" << std::endl;
    // 搜索数据
    index.search(nq, query.get(), k, distances.get(), labels.get());
    std::cout << "search time: " << sw.elapsedSeconds(true) << "s" << std::endl;

    index.opt_level = OptLevel::OPT_TRIANGLE;
    index.search(nq, query.get(), k, distances.get(), labels.get());
    std::cout << "search time: " << sw.elapsedSeconds(true) << "s" << std::endl;

    index.opt_level = OptLevel::OPT_SUBNN_L2;
    index.search(nq, query.get(), k, distances.get(), labels.get());
    std::cout << "search time: " << sw.elapsedSeconds(true) << "s" << std::endl;

    index.opt_level = OptLevel::OPT_SUBNN_IP;
    index.search(nq, query.get(), k, distances.get(), labels.get());
    std::cout << "search time: " << sw.elapsedSeconds(true) << "s" << std::endl;
    // 保存自定义索引的结果
    writeResultsToFile(labels.get(), distances.get(), nq, k, output_file);
    std::cout << "write time: " << sw.elapsedSeconds(true) << "s" << std::endl;

    faiss::IndexFlatL2 quantizer(d);
    faiss::IndexIVFFlat index2(&quantizer, d, nlist);
    index2.nprobe = nprobe;
    std::unique_ptr<idx_t[]> I(new idx_t[k * nq]);
    std::unique_ptr<float[]> D(new float[k * nq]);
    Stopwatch sw2; // 计时器
    index2.train(nb, base.get());// 训练索引
    std::cout << "train time: " << sw2.elapsedSeconds(true) << "s" << std::endl;
    index2.add(nb, base.get());// 添加数据
    std::cout << "add time: " << sw2.elapsedSeconds(true) << "s" << std::endl;
    index2.search(nq, query.get(), k, D.get(), I.get());// 搜索数据
    std::cout << "search time: " << sw2.elapsedSeconds(true) << "s" << std::endl;
    writeResultsToFile(I.get(), D.get(), nq, k, output_file + ".faiss");// 保存faiss索引的结果
}