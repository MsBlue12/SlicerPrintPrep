cmake_minimum_required(VERSION 3.16.3...3.19.7 FATAL_ERROR)

project(SlicerPrintPrep)

#-----------------------------------------------------------------------------
# Extension meta-information
set(EXTENSION_HOMEPAGE "https://github.com/MsBlue12/SlicerPrintPrep")
set(EXTENSION_CATEGORY "Segmentation")
set(EXTENSION_CONTRIBUTORS "MsBlue12")
set(EXTENSION_DESCRIPTION "Make segmented anatomy 3D-printable: thicken thin walls, remove fragile spikes, threads and appendages, and keep chosen regions (such as teeth sockets) exactly as segmented.")
set(EXTENSION_ICONURL "https://raw.githubusercontent.com/MsBlue12/SlicerPrintPrep/main/SlicerPrintPrep.png")
set(EXTENSION_SCREENSHOTURLS "")
set(EXTENSION_DEPENDS "NA")

#-----------------------------------------------------------------------------
# Extension dependencies
find_package(Slicer REQUIRED)
include(${Slicer_USE_FILE})

#-----------------------------------------------------------------------------
# Extension modules
add_subdirectory(PrintPrep)

#-----------------------------------------------------------------------------
include(${Slicer_EXTENSION_GENERATE_CONFIG})
include(${Slicer_EXTENSION_CPACK})
