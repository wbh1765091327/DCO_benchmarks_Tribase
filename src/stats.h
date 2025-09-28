#pragma once
#include <filesystem>
#include <format>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string_view>
#include <vector>
#include <unordered_set>

#include "common.h"
#include "utils.h"

namespace tribase {
class Stats {
   public:
    size_t total_count;

    // triangle part
    size_t skip_triangle_count;
    size_t skip_triangle_large_count;

    // subNN part
    size_t check_subnn_L2_ele_count;
    size_t check_subnn_IP_ele_count;
    size_t check_subnn_L2_count;
    size_t check_subnn_IP_count;
    size_t skip_subnn_L2_count;
    size_t skip_subnn_IP_count;

    size_t simi_update_count;
    size_t dis_calculate_count;

    size_t nlist;
    size_t nprobe;

    double faiss_query_time;
    double query_time;

    OptLevel opt_level;

    double recall;
    double r2;
    float simi_ratio;

    // 汇总统计（不需要每个查询的详细信息）
    size_t total_skipped_ids_count;         // 总跳过ID数量
    size_t total_skipped_true_knn_count;    // 总跳过的真实KNN数量
    float overall_false_pruning_rate;       // 整体错误剪枝率
    
    // 简化：只在需要时才保存每查询详细信息
    std::vector<std::vector<idx_t>> skipped_ids_per_query;
    std::vector<size_t> skipped_true_knn_count_per_query;
    
    // ground truth相关统计 (每个查询的统计)
    std::vector<float> false_pruning_rate_per_query;       // 每个查询的错误剪枝率
    
    // summary
   private:
    float pruning_triangle;
    float pruning_triangle_large;
    float pruning_subnn_L2;
    float pruning_subnn_IP;
    float check_subnn_L2;
    float check_subnn_IP;

    float simi_update_rate;

    float time_speedup;
    float pruning_speedup;

   public:
    void reset() {
        total_count = 0;
        skip_triangle_count = 0;
        skip_triangle_large_count = 0;
        check_subnn_L2_ele_count = 0;
        check_subnn_IP_ele_count = 0;
        check_subnn_L2_count = 0;
        check_subnn_IP_count = 0;
        skip_subnn_L2_count = 0;
        skip_subnn_IP_count = 0;
        simi_update_count = 0;
        
        // 重置新增字段
        total_skipped_ids_count = 0;
        total_skipped_true_knn_count = 0;
        overall_false_pruning_rate = 0.0f;
        skipped_ids_per_query.clear();
        skipped_true_knn_count_per_query.clear();
        false_pruning_rate_per_query.clear();
    }

    Stats() { reset(); }

    // 初始化查询数量
    void initQueries(size_t num_queries) {
        skipped_ids_per_query.resize(num_queries);
        skipped_true_knn_count_per_query.resize(num_queries, 0);
        false_pruning_rate_per_query.resize(num_queries, 0.0f);
        
        // 清空每个查询的跳过ID列表
        for (auto& query_skipped : skipped_ids_per_query) {
            query_skipped.clear();
        }
    }

    // 为特定查询添加被跳过的ID
    void addSkippedId(size_t query_idx, idx_t id) {
        if (query_idx < skipped_ids_per_query.size()) {
            skipped_ids_per_query[query_idx].push_back(id);
        }
    }

    // 为特定查询批量添加被跳过的ID
    void addSkippedIds(size_t query_idx, const std::vector<idx_t>& ids) {
        if (query_idx < skipped_ids_per_query.size()) {
            skipped_ids_per_query[query_idx].insert(
                skipped_ids_per_query[query_idx].end(), ids.begin(), ids.end());
        }
    }

    // 使用ground truth计算特定查询被跳过的真实KNN数量
    void calculateSkippedTrueKNN(size_t query_idx, const std::vector<idx_t>& ground_truth_ids) {
        if (query_idx >= skipped_ids_per_query.size()) return;
        
        std::unordered_set<idx_t> gt_set(ground_truth_ids.begin(), ground_truth_ids.end());
        std::unordered_set<idx_t> skipped_set(
            skipped_ids_per_query[query_idx].begin(), 
            skipped_ids_per_query[query_idx].end());
        
        size_t skipped_true_knn = 0;
        for (idx_t skipped_id : skipped_set) {
            if (gt_set.count(skipped_id) > 0) {
                skipped_true_knn++;
            }
        }
        
        skipped_true_knn_count_per_query[query_idx] = skipped_true_knn;
        false_pruning_rate_per_query[query_idx] = ground_truth_ids.empty() ? 0.0f : 
                                                  (float)skipped_true_knn / ground_truth_ids.size();
    }

    // 使用所有查询的ground truth计算统计信息
    void calculateAllSkippedTrueKNN(const std::vector<std::vector<idx_t>>& all_ground_truth_ids) {
        size_t num_queries = std::min(skipped_ids_per_query.size(), all_ground_truth_ids.size());
        
        for (size_t i = 0; i < num_queries; i++) {
            calculateSkippedTrueKNN(i, all_ground_truth_ids[i]);
        }
        
        // 计算汇总统计
        total_skipped_true_knn_count = 0;
        float sum_false_pruning_rate = 0.0f;
        
        for (size_t i = 0; i < num_queries; i++) {
            total_skipped_true_knn_count += skipped_true_knn_count_per_query[i];
            sum_false_pruning_rate += false_pruning_rate_per_query[i];
        }
        
        overall_false_pruning_rate = num_queries == 0 ? 0.0f : sum_false_pruning_rate / num_queries;
    }

    void summary() {
        dis_calculate_count = total_count - skip_triangle_count - skip_triangle_large_count - skip_subnn_L2_count - skip_subnn_IP_count;
        simi_update_rate = dis_calculate_count == 0 ? 0 : 100.0 * simi_update_count / dis_calculate_count;
        pruning_triangle = skip_triangle_count == 0 ? 0 : 100.0 * skip_triangle_count / total_count;
        pruning_triangle_large = skip_triangle_large_count == 0 ? 0 : 100.0 * skip_triangle_large_count / total_count;
        pruning_subnn_L2 = skip_subnn_L2_count == 0 ? 0 : 100.0 * skip_subnn_L2_count / total_count;
        pruning_subnn_IP = skip_subnn_IP_count == 0 ? 0 : 100.0 * skip_subnn_IP_count / total_count;
        check_subnn_IP = check_subnn_IP_count == 0 ? 0 : 1.0 * check_subnn_IP_ele_count / check_subnn_IP_count;
        check_subnn_L2 = check_subnn_L2_count == 0 ? 0 : 1.0 * check_subnn_L2_ele_count / check_subnn_L2_count;

        time_speedup = query_time == 0 ? 0 : 100.0 * faiss_query_time / query_time;
        pruning_speedup = dis_calculate_count == 0 ? 0 : 100.0 * total_count / dis_calculate_count;
    }

    void print() {
        summary();
        std::cout << std::format("nprobe:{} opt_level: {} simi_ratio: {}\n", nprobe, static_cast<int>(opt_level), simi_ratio)
                  << std::format("tri: {}({:.2f}%) tri_large: {}({:.2f}%) subnn_L2: {}({:.2f}%) subnn_IP: {}({:.2f}%)\n", skip_triangle_count, pruning_triangle, skip_triangle_large_count, pruning_triangle_large, skip_subnn_L2_count, pruning_subnn_L2, skip_subnn_IP_count, pruning_subnn_IP)
                  << std::format("simi_update_rate: {:.2f}% check_L2: {} check_IP: {}\n", simi_update_rate, check_subnn_L2, check_subnn_IP)
                  << std::format("time_speedup: {:.2f}% pruning_speedup: {:.2f}% faiss_query_time: {:.6f} query_time: {:.6f}\n", time_speedup, pruning_speedup, faiss_query_time, query_time)
                  << std::format("recall: {} r2: {} total_skipped_ids: {} total_skipped_true_knn: {} overall_false_pruning_rate: {:.2f}%\n", 
                                recall, r2, total_skipped_ids_count, total_skipped_true_knn_count, overall_false_pruning_rate * 100);
    }

    void toCsv(std::string filename, bool append, std::string dataset = "Unknown") {
        CsvWriter writer(filename,
                         {"dataset", "nlist", "nprobe", "opt_level", "simi_ratio",
                          "tri", "tri_large", "subnn_L2", "subnn_IP", "simi_update_rate",
                          "check_L2", "check_IP",
                          "time_speedup", "pruning_speedup", "query_time",
                          "recall", "r2", "total_skipped_ids", "total_skipped_true_knn", "overall_false_pruning_rate"},
                         append, false);
        summary();
        writer << dataset << nlist << nprobe << static_cast<int>(opt_level) << simi_ratio
               << skip_triangle_count << skip_triangle_large_count << skip_subnn_L2_count << skip_subnn_IP_count << simi_update_rate / 100
               << check_subnn_L2 << check_subnn_IP
               << time_speedup / 100 << pruning_speedup / 100 << query_time
               << recall << r2 << total_skipped_ids_count << total_skipped_true_knn_count << overall_false_pruning_rate << std::endl;
    }

    // 获取总的跳过ID统计信息
    size_t getTotalSkippedIdsCount() const {
        size_t total = 0;
        for (const auto& query_skipped : skipped_ids_per_query) {
            total += query_skipped.size();
        }
        return total;
    }

    // 获取特定查询的跳过ID数量
    size_t getSkippedIdsCount(size_t query_idx) const {
        if (query_idx < skipped_ids_per_query.size()) {
            return skipped_ids_per_query[query_idx].size();
        }
        return 0;
    }
};

inline Stats mergeStats(std::vector<Stats>& stats) {
    Stats merged;
    for (auto& s : stats) {
        merged.total_count += s.total_count;
        merged.skip_triangle_count += s.skip_triangle_count;
        merged.skip_triangle_large_count += s.skip_triangle_large_count;
        merged.check_subnn_L2_ele_count += s.check_subnn_L2_ele_count;
        merged.check_subnn_IP_ele_count += s.check_subnn_IP_ele_count;
        merged.check_subnn_L2_count += s.check_subnn_L2_count;
        merged.check_subnn_IP_count += s.check_subnn_IP_count;
        merged.skip_subnn_L2_count += s.skip_subnn_L2_count;
        merged.skip_subnn_IP_count += s.skip_subnn_IP_count;
        merged.simi_update_count += s.simi_update_count;
        
        // 只合并汇总的错误剪枝统计
        merged.total_skipped_true_knn_count += s.total_skipped_true_knn_count;
        merged.total_skipped_ids_count += s.total_skipped_ids_count;
    }
    return merged;
}
}  // namespace tribase