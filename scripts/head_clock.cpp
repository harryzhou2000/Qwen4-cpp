// Compare projections on the same real target activations. No argmax, downloads or logging
// within the timed intervals. Compute all panels on both paths, including on a rejection.
if (m == 64) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    for (int rows : {16, 32, 64}) {
        const auto time_head = [&](bool tiled) {
            CUDA_CHECK(cudaEventRecord(start, stream_.get()));
            if (tiled) {
                kernels::dense::hybrid_head(wp.final_h.data, rows, lm_head.w, logits, stream_.get());
            } else {
                for (int off = 0; off < rows; off += 8)
                    lm_head.forward(c, {wp.final_h.data + off * model_.hidden, 8, model_.hidden},
                                    {logits + off * model_.vocab_size, 8, model_.vocab_size});
            }
            CUDA_CHECK(cudaEventRecord(stop, stream_.get()));
            CUDA_CHECK(cudaEventSynchronize(stop));
            float ms = 0;
            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
            return ms;
        };
        time_head(false);
        time_head(true);
        const float orig = time_head(false);
        const float fast = time_head(true);
        const float reverse_fast = time_head(true);
        const float reverse_orig = time_head(false);
        std::fprintf(stderr, "[head-time] %d %.6f %.6f %.6f %.6f\n",
                     rows, orig, fast, reverse_fast, reverse_orig);
    }
    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));
}
