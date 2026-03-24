CC = gcc
CFLAGS = -O2 -fPIC -Wall -Wextra -I/usr/include
LDFLAGS = -shared

TARGET = libh5lzf.so

all: $(TARGET)

$(TARGET): lzf_plugin.c
	$(CC) $(CFLAGS) $(LDFLAGS) -o $@ $<

clean:
	rm -f $(TARGET)

.PHONY: all clean
