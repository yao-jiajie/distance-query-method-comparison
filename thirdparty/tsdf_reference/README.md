# Supplied TSDF reference

`fusion.py` is copied byte for byte from the user-supplied `tsdf_reconros2.zip`, previously retained in the geometry-simplification-comparison project. The source manifest records the archive, original file hash and archived Git commit. The source retains its Andy Zeng copyright notice.

Method03 uses the normalized TSDF definition and grid-node sign convention as a reference. Its offline mesh adapter implements distance sampling and normalization separately; it does not execute RGB-D integration, camera/ROS imports, GPU setup or the original volume container. No additional upstream license or distribution permission is inferred.
