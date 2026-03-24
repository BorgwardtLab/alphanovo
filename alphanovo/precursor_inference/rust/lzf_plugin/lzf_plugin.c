/*
 * Standalone HDF5 LZF filter plugin (filter ID 32000).
 *
 * LZF codec by Marc Alexander Lehmann (BSD-2-Clause).
 * HDF5 filter wrapper based on h5py's lzf_filter.c.
 */

#include <stdlib.h>
#include <string.h>
#include "hdf5.h"

#define H5Z_FILTER_LZF 32000

static unsigned int
lzf_decompress(const void *const in_data, unsigned int in_len,
               void *out_data, unsigned int out_len)
{
    const unsigned char *ip = (const unsigned char *)in_data;
    unsigned char       *op = (unsigned char *)out_data;
    const unsigned char *const in_end  = ip + in_len;
    unsigned char       *const out_end = op + out_len;

    while (ip < in_end) {
        unsigned int ctrl = *ip++;

        if (ctrl < (1 << 5)) {
            ctrl++;

            if (op + ctrl > out_end || ip + ctrl > in_end)
                return 0;

            memcpy(op, ip, ctrl);
            ip += ctrl;
            op += ctrl;
        } else {
            unsigned int len = ctrl >> 5;
            unsigned char *ref = op - ((ctrl & 0x1f) << 8) - 1;

            if (ip >= in_end)
                return 0;

            if (len == 7) {
                len += *ip++;
                if (ip >= in_end)
                    return 0;
            }

            ref -= *ip++;
            len += 2;

            if (op + len > out_end || ref < (unsigned char *)out_data)
                return 0;

            while (len--)
                *op++ = *ref++;
        }
    }

    return (unsigned int)(op - (unsigned char *)out_data);
}

#define HLOG     16
#define HSIZE    (1u << HLOG)
#define MAX_LIT  (1 << 5)
#define MAX_OFF  (1 << 13)
#define MAX_REF  ((1 << 8) + (1 << 3))

#define FRST(p) (((unsigned)(p)[0] << 8) | (p)[1])
#define NEXT(v,p) (((v) << 8) | (p)[2])
#define IDX(h) ((((h) ^ ((h) << 5)) >> (3*8 - HLOG)) & (HSIZE - 1))

static unsigned int
lzf_compress(const void *const in_data, unsigned int in_len,
             void *out_data, unsigned int out_len)
{
    const unsigned char **htab;
    const unsigned char *ip = (const unsigned char *)in_data;
    unsigned char *op = (unsigned char *)out_data;
    const unsigned char *in_end = ip + in_len;
    unsigned char *out_end = op + out_len;
    const unsigned char *ref;
    unsigned int hval;
    int lit;
    unsigned long off;

    if (!in_len || !out_len)
        return 0;

    htab = (const unsigned char **)calloc(HSIZE, sizeof(const unsigned char *));
    if (!htab)
        return 0;

    lit = 0;
    op++;

    hval = FRST(ip);

    while (ip < in_end - 2) {
        hval = NEXT(hval, ip);
        unsigned int idx = IDX(hval);
        ref = htab[idx];
        htab[idx] = ip;

        if (ref != NULL
            && (off = (unsigned long)(ip - ref - 1)) < MAX_OFF
            && ref >= (const unsigned char *)in_data
            && ref[2] == ip[2]
            && ref[0] == ip[0]
            && ref[1] == ip[1]) {
            unsigned int len = 2;
            unsigned int maxlen = (unsigned int)(in_end - ip) - len;
            if (maxlen > MAX_REF)
                maxlen = MAX_REF;

            if (op + 3 + 1 >= out_end) {
                free(htab);
                return 0;
            }

            do {
                len++;
            } while (len < maxlen && ref[len] == ip[len]);

            if (lit) {
                *op++ = (unsigned char)(lit - 1);
                lit = -lit;
                while (lit) {
                    *op++ = ip[lit];
                    lit++;
                }
            } else {
                op--;
            }

            len -= 2;
            ip++;

            if (len < 7) {
                *op++ = (unsigned char)((off >> 8) + (len << 5));
            } else {
                *op++ = (unsigned char)((off >> 8) + (7 << 5));
                *op++ = (unsigned char)(len - 7);
            }

            *op++ = (unsigned char)off;

            lit = 0;
            op++;
            ip += len + 1;

            if (ip >= in_end - 2)
                break;

            hval = FRST(ip);
        } else {
            if (op >= out_end) {
                free(htab);
                return 0;
            }

            lit++;
            *op++ = ip[1];
            ip++;

            if (lit == MAX_LIT) {
                op[-lit - 1] = (unsigned char)(lit - 1);
                lit = 0;
                op++;
            }
        }
    }

    if (op + 3 > out_end) {
        free(htab);
        return 0;
    }

    while (ip < in_end) {
        lit++;
        *op++ = *ip++;

        if (lit == MAX_LIT) {
            op[-lit - 1] = (unsigned char)(lit - 1);
            lit = 0;
            op++;
        }
    }

    op[-lit - 1] = (unsigned char)(lit - 1);

    free(htab);
    return (unsigned int)(op - (unsigned char *)out_data);
}

static size_t
lzf_filter(unsigned int flags, size_t cd_nelmts,
           const unsigned int cd_values[], size_t nbytes,
           size_t *buf_size, void **buf)
{
    void *outbuf = NULL;

    if (flags & H5Z_FLAG_REVERSE) {
        size_t out_size;

        if (cd_nelmts >= 3) {
            out_size = (size_t)cd_values[2];
        } else if (cd_nelmts >= 1) {
            out_size = (size_t)cd_values[0];
        } else {
            out_size = nbytes * 10;
        }

        if (out_size == 0)
            out_size = nbytes * 10;

        for (int attempt = 0; attempt < 10; attempt++) {
            outbuf = malloc(out_size);
            if (!outbuf)
                return 0;

            unsigned int n = lzf_decompress(*buf, (unsigned int)nbytes,
                                            outbuf, (unsigned int)out_size);
            if (n > 0) {
                free(*buf);
                *buf = outbuf;
                *buf_size = out_size;
                return (size_t)n;
            }

            free(outbuf);
            outbuf = NULL;
            out_size *= 2;
        }

        return 0;
    } else {
        size_t out_size = nbytes + (nbytes / 16) + 64 + 3;
        outbuf = malloc(out_size);
        if (!outbuf)
            return 0;

        unsigned int n = lzf_compress(*buf, (unsigned int)nbytes,
                                      outbuf, (unsigned int)out_size);
        if (n == 0) {
            free(outbuf);
            return 0;
        }

        free(*buf);
        *buf = outbuf;
        *buf_size = out_size;
        return (size_t)n;
    }
}

static const H5Z_class2_t lzf_filter_class = {
    H5Z_CLASS_T_VERS,
    H5Z_FILTER_LZF,
    1, 1,
    "lzf",
    NULL, NULL,
    lzf_filter,
};

H5PL_type_t H5PLget_plugin_type(void) { return H5PL_TYPE_FILTER; }
const void *H5PLget_plugin_info(void) { return &lzf_filter_class; }
