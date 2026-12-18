# Render the overview animation as a looping GIF.
MEDIA_DIR ?= ../../outputs/animation
SIZE_PX ?= 720
FRAME_RATE ?= 15

movie := $(MEDIA_DIR)/videos/overview/$(SIZE_PX)p$(FRAME_RATE)/Overview.mov
white := color=white:s=$(SIZE_PX)x$(SIZE_PX):r=$(FRAME_RATE)
# One undithered palette keeps flat colours clean and lets unchanged frames collapse.
palette := split[a][b];[a]palettegen=stats_mode=diff[p];[b][p]paletteuse=dither=none:diff_mode=rectangle

# manim writes a lossless movie only for transparent renders, so the frames are
# rendered transparent and composited on white while encoding.
.PHONY: gif
gif:
	uv run manim render --transparent --format mov --resolution $(SIZE_PX),$(SIZE_PX) \
		--fps $(FRAME_RATE) --media_dir $(MEDIA_DIR) overview.py Overview
	ffmpeg -y -loglevel error -i $(movie) \
		-filter_complex "$(white)[bg];[bg][0:v]overlay=shortest=1,$(palette)" \
		$(MEDIA_DIR)/alphanovo_overview.gif
