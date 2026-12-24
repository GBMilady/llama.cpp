#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

struct ggml_tensor;

class llama_io_write_i {
public:
    llama_io_write_i() = default;
    virtual ~llama_io_write_i() = default;

    virtual void write(const void * src, size_t size) = 0;
    virtual void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) = 0;

    virtual bool layout_only() const { return false; }

    // bytes written so far
    virtual size_t n_bytes() = 0;

    // Patch 0065: optional underlying file hooks for zero-copy write-through .state finalize
    virtual int          file_fd()   const { return -1; }
    virtual int64_t      file_tell() const { return -1; }
    virtual const char * file_path() const { return nullptr; }
    virtual bool         file_skip(size_t /*size*/) { return false; }

    void write_string(const std::string & str);
};

class llama_io_read_i {
public:
    llama_io_read_i() = default;
    virtual ~llama_io_read_i() = default;

    virtual void read(void * dst, size_t size) = 0;
    virtual void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) = 0;

    // drop tensor data that has been read but not yet applied (e.g. when a restore fails)
    virtual void discard() {}

    // bytes read so far
    virtual size_t n_bytes() = 0;

    // optional underlying file descriptor / offset / skip hooks for zero-copy mmap state backing
    virtual int     file_fd()   const { return -1; }
    virtual int64_t file_tell() const { return -1; }
    virtual bool    file_skip(size_t /*size*/) { return false; }

    void read_string(std::string & str);
};
