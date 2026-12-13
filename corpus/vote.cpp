// Offline constrained labeler for llama.cpp b13171. Compile per docs/corpus.md.
// One shared prompt, independent causal attention per pair. Read only blind.tsv.
#include "llama.h"
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace std;
constexpr int parallel = 24, capacity = 1536;
const string prompt = R"(给中文对话标注。每句话末尾填一个类别字母，最后判断乙是否完整复述甲。
A 客观事实、数据或状态
B 明确决定、行动承诺
C 有依据的分析、因果解释
D 具体建议、可执行的提议
E 问题、寒暄、空话
复述填Y，否则N。人、时间、数字或立场不同填N。例子：
甲今天有三人请假=A
乙今天请假的有三位=A
同义=Y
甲我明天会去取票=B
乙建议你周五再去取票=D
同义=N
甲光线太弱导致照片很暗=C
乙照片暗是因为光线不足=C
同义=Y
甲我觉得这事很重要=E
乙这事很复杂=E
同义=N
甲不如先核对账单=D
乙建议先查一遍账单=D
同义=Y
甲今天有四场活动=A
乙今天一共有两场活动=A
同义=N
)";

struct Row {
    string id;
    int first, second, same;
};

int main(int argc, char **argv) try {
    if (argc < 2) throw invalid_argument("vote MODEL.gguf [threads] < blind.tsv > logits.tsv");
    ggml_backend_load_all();
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto model = llama_model_load_from_file(argv[1], mp);
    if (!model) throw runtime_error("loading model failed");
    auto vocab = llama_model_get_vocab(model);
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = capacity;
    cp.n_ubatch = 512;
    cp.n_seq_max = parallel;
    cp.n_threads = cp.n_threads_batch = argc > 2 ? stoi(argv[2]) : 4;
    cp.kv_unified = true;
    auto ctx = llama_init_from_model(model, cp);
    if (!ctx) throw runtime_error("loading context failed");
    auto batch = llama_batch_init(capacity, 0, parallel);
    auto encode = [&](const string &s) {
        vector<llama_token> tokens(s.size()+8);
        int n = llama_tokenize(vocab, s.data(), s.size(), tokens.data(), tokens.size(), false, false);
        if (n < 1) throw runtime_error("tokenization failed");
        tokens.resize(n);
        return tokens;
    };
    auto append = [&](const string &s, int seq, int &pos) {
        for (auto token: encode(s)) {
            if (batch.n_tokens >= capacity) throw runtime_error("batch too large");
            int i = batch.n_tokens++;
            batch.token[i] = token;
            batch.pos[i] = pos++;
            batch.n_seq_id[i] = seq < 0 ? parallel : 1;
            for (int j = 0; j < batch.n_seq_id[i]; j++) batch.seq_id[i][j] = seq < 0 ? j : seq;
            batch.logits[i] = false;
        }
        batch.logits[batch.n_tokens-1] = true;
        return batch.n_tokens-1;
    };
    vector<llama_token> choices;
    for (char c : string("ABCDEYN")) {
        // SentencePiece can prefix a standalone string with a space token.
        // The prompt terminates at '='. Use the bare label, as in the examples.
        llama_token id = 0;
        for (; id < llama_vocab_n_tokens(vocab); ++id) {
            if (string(1, c) == llama_vocab_get_text(vocab, id)) break;
        }
        if (id == llama_vocab_n_tokens(vocab)) throw runtime_error("label not atomic");
        choices.push_back(id);
    }
    int prefix = 0;
    append(prompt,-1,prefix);
    if (llama_decode(ctx,batch)) throw runtime_error("prefix failed");
    int done = 0, tokens = 0;
    auto begin = chrono::steady_clock::now();
    cout << fixed << setprecision(4);
    while (cin) {
        batch.n_tokens = 0;
        vector<Row> rows;
        string line;
        while (rows.size() < parallel && getline(cin,line)) {
            auto a = line.find('\t'), b = line.find('\t',a+1);
            if (a == string::npos || b == string::npos || line.find('\t',b+1) != string::npos)
                throw runtime_error("expected group, left and right");
            int seq = rows.size(), pos = prefix;
            // Never reveal any label, even the model's own prediction.
            int first = append("甲"+line.substr(a+1,b-a-1)+"=",seq,pos);
            int second = append("?\n乙"+line.substr(b+1)+"=",seq,pos);
            int same = append("?\n同义=",seq,pos);
            rows.push_back({line.substr(0,a),first,second,same});
        }
        if (rows.empty()) break;
        if (llama_decode(ctx,batch)) throw runtime_error("batch failed");
        for (const auto &r: rows) {
            cout << r.id;
            for (int i : {r.first,r.second,r.same}) {
                auto logits = llama_get_logits_ith(ctx,i);
                if (!logits) throw runtime_error("missing logits");
                for (int k = (i == r.same ? 5 : 0); k < (i == r.same ? 7 : 5); k++)
                    cout << '\t' << logits[choices[k]];
            }
            cout << '\n';
        }
        cout.flush();
        if (!llama_memory_seq_rm(llama_get_memory(ctx),-1,prefix,-1))
            throw runtime_error("KV reset failed");
        done += rows.size();
        tokens += batch.n_tokens;
        double elapsed = chrono::duration<double>(chrono::steady_clock::now()-begin).count();
        cerr << done << " pairs " << elapsed << " s " << tokens / elapsed << " tok/s\n";
    }
    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
} catch (exception &e) {
    cerr << e.what() << '\n';
    return 1;
}
