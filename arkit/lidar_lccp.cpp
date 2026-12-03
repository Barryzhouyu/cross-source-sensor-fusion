// Geometry-only PCL VCCS + LCCP. Input: packed float32 XYZ; output: uint32 labels.
#include <pcl/segmentation/supervoxel_clustering.h>
#include <pcl/segmentation/lccp_segmentation.h>
#include <fstream>
#include <iostream>
#include <map>
#include <cstdlib>
int main(int argc, char **argv) {
  if (argc != 3) { std::cerr << "input.xyz.bin output.labels.bin\n"; return 2; }
  using Point = pcl::PointXYZRGBA;
  auto cloud = pcl::PointCloud<Point>::Ptr(new pcl::PointCloud<Point>);
  std::ifstream in(argv[1], std::ios::binary);
  if (!in) return 3;
  float xyz[3];
  while (in.read(reinterpret_cast<char*>(xyz), sizeof(xyz))) {
    Point p; p.x=xyz[0]; p.y=xyz[1]; p.z=xyz[2]; p.r=p.g=p.b=0; p.a=255;
    cloud->push_back(p);
  }
  if (cloud->empty()) return 4;
  const float voxel=0.05f, seed=0.30f;
  pcl::SupervoxelClustering<Point> sv(voxel, seed);
  sv.setUseSingleCameraTransform(false);
  sv.setInputCloud(cloud);
  sv.setColorImportance(0.0f); sv.setSpatialImportance(0.4f); sv.setNormalImportance(1.0f);
  std::map<uint32_t, pcl::Supervoxel<Point>::Ptr> supervoxels;
  sv.extract(supervoxels);
  std::multimap<uint32_t,uint32_t> adjacency;
  sv.getSupervoxelAdjacency(adjacency);
  pcl::LCCPSegmentation<Point> lccp;
  lccp.setConcavityToleranceThreshold(10.0f);
  lccp.setSanityCheck(true);
  lccp.setSmoothnessCheck(true, voxel, seed, 0.1f);
  lccp.setKFactor(0); lccp.setMinSegmentSize(0);
  lccp.setInputSupervoxels(supervoxels, adjacency); lccp.segment();
  auto labeled = sv.getLabeledCloud(); lccp.relabelCloud(*labeled);
  if (labeled->size() != cloud->size()) return 5;
  std::ofstream out(argv[2], std::ios::binary);
  for (size_t i=0; i<cloud->size(); ++i) {
    if (std::abs((*labeled)[i].x-(*cloud)[i].x)>1e-5 ||
        std::abs((*labeled)[i].y-(*cloud)[i].y)>1e-5 ||
        std::abs((*labeled)[i].z-(*cloud)[i].z)>1e-5) return 6;
    uint32_t label=(*labeled)[i].label;
    out.write(reinterpret_cast<char*>(&label), sizeof(label));
  }
  std::cout << cloud->size() << " points, " << supervoxels.size() << " supervoxels\n";
  return out.good() ? 0 : 7;
}
