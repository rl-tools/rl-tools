#if defined(RL_TOOLS_HYPERLUX_BACKEND_OPTIX)
#include "cuda_staging.h"
#endif

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/map.h>

#include "verbosity.h"
#include <rl_tools/operations/cpu_mux.h>
#include <rl_tools/hyperlux/operations_cpu_common.h>
#include <rl_tools/hyperlux/primitives/operations_cpu.h>
#include <rl_tools/hyperlux/datasets/glb/operations_cpu.h>
#include <rl_tools/hyperlux/datasets/procthor/catalog.h>
#include <rl_tools/hyperlux/datasets/hssd/catalog.h>
#include <rl_tools/hyperlux/datasets/originals/catalog.h>
#include <rl_tools/hyperlux/datasets/annotations/free_space.h>
#include <rl_tools/hyperlux/datasets/annotations/cache.h>

#include "bindings.h"
#include <nanobind/stl/optional.h>

#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace nb = nanobind;
namespace rlt = rl_tools;
namespace rrt = rl_tools::hyperlux;

using hyperlux::FloatArray;
using hyperlux::Transform;
using hyperlux::Vec3;
using hyperlux::Vec4;
using hyperlux::extract_transform;
using hyperlux::make_owned_array;

using DEVICE = rlt::devices::DEVICE_FACTORY<hyperlux::CPUSpecification>;
static DEVICE g_device;
using rlt::segmentation_taxonomy;
using rlt::assign_segmentation_class;
using rlt::remap_segmentation_classes;

static rlt::hyperlux::Joint::Type parse_joint_type(const std::string& name){
    if(name == "fixed"){
        return rlt::hyperlux::Joint::Type::FIXED;
    }
    if(name == "revolute"){
        return rlt::hyperlux::Joint::Type::REVOLUTE;
    }
    if(name == "prismatic"){
        return rlt::hyperlux::Joint::Type::PRISMATIC;
    }
    throw std::invalid_argument("hyperlux: unknown joint type \"" + name + "\" (fixed, revolute, prismatic)");
}

static const char* joint_type_name(rlt::hyperlux::Joint::Type type){
    switch(type){
        case rlt::hyperlux::Joint::Type::FIXED: return "fixed";
        case rlt::hyperlux::Joint::Type::REVOLUTE: return "revolute";
        case rlt::hyperlux::Joint::Type::PRISMATIC: return "prismatic";
    }
    throw std::logic_error("hyperlux: joint type without a name");
}

// a part by index or by its object's name (which must be unique)
static size_t part_index(const rrt::ObjectAssembly& assembly, nb::handle part){
    if(nb::isinstance<nb::str>(part)){
        const std::string name = nb::cast<std::string>(part);
        size_t found = assembly.parts.size();
        for(size_t part_i = 0; part_i < assembly.parts.size(); part_i++){
            if(assembly.objects[assembly.parts[part_i].object].name == name){
                if(found != assembly.parts.size()){
                    throw std::invalid_argument("hyperlux: several parts are named \"" + name + "\"");
                }
                found = part_i;
            }
        }
        if(found == assembly.parts.size()){
            throw std::invalid_argument("hyperlux: no part named \"" + name + "\"");
        }
        return found;
    }
    const size_t index = nb::cast<size_t>(part);
    if(index >= assembly.parts.size()){
        throw std::invalid_argument("hyperlux: part index out of range");
    }
    return index;
}

// the Python-facing "Scene" is a Bundle: the composed scene plus its loader/computed
// metadata (bounds, max ray length), which the renderer consumes at init
using SceneBundle = rlt::hyperlux::Bundle<float>;

template <typename TARGET, typename... MODES>
static bool load_dispatch(TARGET& target, const std::string& path, int fidelity, bool rgb, const MODES&... modes){
    using rlt::load;
    switch(fidelity){
        case 0: return rgb ? load<rrt::Low, true>(g_device, target, path, modes...) : load<rrt::Low, false>(g_device, target, path, modes...);
        case 1: return rgb ? load<rrt::Medium, true>(g_device, target, path, modes...) : load<rrt::Medium, false>(g_device, target, path, modes...);
        case 2: return rgb ? load<rrt::High, true>(g_device, target, path, modes...) : load<rrt::High, false>(g_device, target, path, modes...);
        case 3: return rgb ? load<rrt::VeryHigh, true>(g_device, target, path, modes...) : load<rrt::VeryHigh, false>(g_device, target, path, modes...);
    }
    throw std::invalid_argument("hyperlux: fidelity must be in [0, 3]");
}

template <typename TARGET>
static std::string taxonomy_name(const TARGET& target){
    const auto taxonomy = segmentation_taxonomy(g_device, target);
    return taxonomy ? taxonomy->name : std::string{};
}

template <typename TARGET>
static std::map<uint32_t, std::string> class_names(const TARGET& target){
    const auto taxonomy = segmentation_taxonomy(g_device, target);
    return taxonomy ? taxonomy->classes : std::map<uint32_t, std::string>{};
}

static std::shared_ptr<const rlt::hyperlux::SegmentationTaxonomy> make_taxonomy(const std::string& name, const std::map<uint32_t, std::string>& classes){
    if(name.empty() && classes.empty()){
        return nullptr;
    }
    return std::make_shared<const rlt::hyperlux::SegmentationTaxonomy>(rlt::hyperlux::SegmentationTaxonomy{name, classes});
}

template <typename TARGET>
static void remap_labels(TARGET& target, const std::map<uint32_t, uint32_t>& mapping, const std::string& taxonomy, const std::map<uint32_t, std::string>& classes){
    remap_segmentation_classes(g_device, target, mapping, make_taxonomy(taxonomy, classes));
}

static rrt::Mesh make_mesh(FloatArray vertices, nb::ndarray<const int32_t, nb::c_contig, nb::device::cpu> indices,
                           Vec3 color, nb::object normals, nb::object tex_coords,
                           float metallic, float roughness, Vec3 emissive){
    if(vertices.ndim() != 2 || vertices.shape(1) != 3){
        throw std::invalid_argument("hyperlux: vertices must have shape (V, 3) and dtype float32");
    }
    if(indices.ndim() != 2 || indices.shape(1) != 3){
        throw std::invalid_argument("hyperlux: indices must have shape (F, 3) and dtype int32");
    }
    rrt::Mesh mesh;
    const size_t num_vertices = vertices.shape(0);
    const size_t num_faces = indices.shape(0);
    mesh.vertices.assign(vertices.data(), vertices.data() + num_vertices * 3);
    mesh.indices.assign(indices.data(), indices.data() + num_faces * 3);
    mesh.color[0] = color[0]; mesh.color[1] = color[1]; mesh.color[2] = color[2];
    mesh.metallic = metallic;
    mesh.roughness = roughness;
    mesh.emissive[0] = emissive[0]; mesh.emissive[1] = emissive[1]; mesh.emissive[2] = emissive[2];
    if(!normals.is_none()){
        auto normals_array = nb::cast<FloatArray>(normals);
        if(normals_array.ndim() != 2 || normals_array.shape(0) != num_vertices || normals_array.shape(1) != 3){
            throw std::invalid_argument("hyperlux: normals must have shape (V, 3) and dtype float32");
        }
        mesh.normals.assign(normals_array.data(), normals_array.data() + num_vertices * 3);
    }
    else {
        // area-weighted vertex normals so meshes shade correctly under normal/PBR tiers
        mesh.normals.assign(num_vertices * 3, 0.0f);
        for(size_t face = 0; face < num_faces; face++){
            const int32_t i0 = mesh.indices[face * 3 + 0], i1 = mesh.indices[face * 3 + 1], i2 = mesh.indices[face * 3 + 2];
            const float* v0 = &mesh.vertices[(size_t)i0 * 3];
            const float* v1 = &mesh.vertices[(size_t)i1 * 3];
            const float* v2 = &mesh.vertices[(size_t)i2 * 3];
            const float e1[3] = {v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]};
            const float e2[3] = {v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]};
            const float n[3] = {
                e1[1] * e2[2] - e1[2] * e2[1],
                e1[2] * e2[0] - e1[0] * e2[2],
                e1[0] * e2[1] - e1[1] * e2[0]
            };
            for(int32_t index : {i0, i1, i2}){
                mesh.normals[(size_t)index * 3 + 0] += n[0];
                mesh.normals[(size_t)index * 3 + 1] += n[1];
                mesh.normals[(size_t)index * 3 + 2] += n[2];
            }
        }
        for(size_t vertex = 0; vertex < num_vertices; vertex++){
            float* n = &mesh.normals[vertex * 3];
            const float length = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
            if(length > 0){
                n[0] /= length; n[1] /= length; n[2] /= length;
            }
        }
    }
    if(!tex_coords.is_none()){
        auto uv_array = nb::cast<FloatArray>(tex_coords);
        if(uv_array.ndim() != 2 || uv_array.shape(0) != num_vertices || uv_array.shape(1) != 2){
            throw std::invalid_argument("hyperlux: tex_coords must have shape (V, 2) and dtype float32");
        }
        mesh.tex_coords.assign(uv_array.data(), uv_array.data() + num_vertices * 2);
    }
    return mesh;
}


template <typename DATASET>
static void register_catalog_bindings(nb::module_& m, const char* name){
    nb::class_<DATASET>(m, name)
        .def(nb::init<>())
        .def_prop_ro("name", [](const DATASET&){ return DATASET::NAME; })
        .def_prop_ro("source", [](const DATASET&){ return DATASET::SOURCE; })
        .def_prop_ro("split", [](const DATASET&){ return DATASET::SPLIT; })
        .def_prop_ro("representation", [](const DATASET&){ return DATASET::REPRESENTATION; })
        .def_prop_ro("references", [](const DATASET&){
            std::vector<std::string> references;
            references.reserve(DATASET::NUM_SCENES);
            for(const auto& scene : DATASET::SCENES){
                references.emplace_back(scene.reference);
            }
            return references;
        })
        .def("__len__", [](const DATASET&){ return DATASET::NUM_SCENES; })
        .def("__getitem__", [](const DATASET&, int64_t index){
            if(index < 0){
                index += static_cast<int64_t>(DATASET::NUM_SCENES);
            }
            if(index < 0 || index >= static_cast<int64_t>(DATASET::NUM_SCENES)){
                throw nb::index_error((std::string(DATASET::NAME) + " scene index out of range").c_str());
            }
            return DATASET::SCENES[index];
        })
        .def("__getitem__", [](const DATASET&, const std::string& id){
            for(const auto& scene : DATASET::SCENES){
                if(scene.id == id){
                    return scene;
                }
            }
            throw nb::key_error(id.c_str());
        });
}

static void register_dataset_bindings(nb::module_& m){
    using SCENE = rlt::hyperlux::datasets::SceneReference;
    nb::class_<SCENE>(m, "SceneReference")
        .def_ro("id", &SCENE::id)
        .def_ro("reference", &SCENE::reference);
    auto procthor = m.def_submodule("procthor");
    register_catalog_bindings<rlt::hyperlux::datasets::procthor::Train200>(procthor, "Train200");
    auto hssd = m.def_submodule("hssd");
    register_catalog_bindings<rlt::hyperlux::datasets::hssd::Train125>(hssd, "Train125");
    register_catalog_bindings<rlt::hyperlux::datasets::hssd::Val43>(hssd, "Val43");
    auto originals = m.def_submodule("originals");
    register_catalog_bindings<rlt::hyperlux::datasets::originals::Dataset>(originals, "Dataset");
}

NB_MODULE(hyperlux_core, m){
    m.doc() = "Shared scene types and camera utilities for the RLtools raytracer";
    m.attr("AGENT_SEGMENTATION_CLASS") = rlt::hyperlux::segmentation::AGENT;
    m.def("_set_verbosity", &hyperlux::set_verbosity);
    register_dataset_bindings(m);
#if defined(RL_TOOLS_HYPERLUX_BACKEND_OPTIX)
    m.attr("HAS_CUDA") = true;
    hyperlux::register_cuda_staging(m);
#else
    m.attr("HAS_CUDA") = false;
#endif
    nb::class_<rrt::SceneLight>(m, "SceneLight")
        .def_static("directional", [](Vec3 direction, Vec3 color, float radius){
            rrt::SceneLight light{};
            light.type = 0;
            for(int i = 0; i < 3; i++){ light.direction[i] = direction[i]; light.color[i] = color[i]; }
            light.radius = radius;
            return light;
        }, nb::arg("direction"), nb::arg("color"), nb::kw_only(), nb::arg("radius") = rrt::SceneLight{}.radius, "radius: angular radius (rad)")
        .def_static("point", [](Vec3 position, Vec3 color, Vec3 attenuation, float radius){
            rrt::SceneLight light{};
            light.type = 1;
            for(int i = 0; i < 3; i++){ light.position[i] = position[i]; light.color[i] = color[i]; }
            light.attenuation_constant = attenuation[0];
            light.attenuation_linear = attenuation[1];
            light.attenuation_quadratic = attenuation[2];
            light.radius = radius;
            return light;
        }, nb::arg("position"), nb::arg("color"), nb::kw_only(), nb::arg("attenuation") = Vec3{1.0f, 0.0f, 0.0f}, nb::arg("radius") = rrt::SceneLight{}.radius, "radius: sphere radius (m)")
        .def_static("spot", [](Vec3 position, Vec3 direction, Vec3 color, float cos_inner_cone, float cos_outer_cone, Vec3 attenuation, float radius){
            rrt::SceneLight light{};
            light.type = 2;
            for(int i = 0; i < 3; i++){ light.position[i] = position[i]; light.direction[i] = direction[i]; light.color[i] = color[i]; }
            light.cos_inner_cone = cos_inner_cone;
            light.cos_outer_cone = cos_outer_cone;
            light.attenuation_constant = attenuation[0];
            light.attenuation_linear = attenuation[1];
            light.attenuation_quadratic = attenuation[2];
            light.radius = radius;
            return light;
        }, nb::arg("position"), nb::arg("direction"), nb::arg("color"), nb::kw_only(), nb::arg("cos_inner_cone"), nb::arg("cos_outer_cone"), nb::arg("attenuation") = Vec3{1.0f, 0.0f, 0.0f}, nb::arg("radius") = rrt::SceneLight{}.radius, "radius: sphere radius (m)")
        .def_prop_ro("type", [](const rrt::SceneLight& light){ return light.type; })
        .def_prop_ro("radius", [](const rrt::SceneLight& light){ return light.radius; });

    nb::class_<rrt::Mesh>(m, "Mesh")
        .def("__init__", [](rrt::Mesh* mesh, FloatArray vertices, nb::ndarray<const int32_t, nb::c_contig, nb::device::cpu> indices,
                            Vec3 color, nb::object normals, nb::object tex_coords, float metallic, float roughness, Vec3 emissive){
            new (mesh) rrt::Mesh(make_mesh(vertices, indices, color, normals, tex_coords, metallic, roughness, emissive));
        }, nb::arg("vertices"), nb::arg("indices"), nb::kw_only(), nb::arg("color") = Vec3{0.8f, 0.8f, 0.8f},
           nb::arg("normals") = nb::none(), nb::arg("tex_coords") = nb::none(),
           nb::arg("metallic") = 0.0f, nb::arg("roughness") = 1.0f, nb::arg("emissive") = Vec3{0.0f, 0.0f, 0.0f})
        .def_prop_ro("num_vertices", [](const rrt::Mesh& mesh){ return mesh.vertices.size() / 3; })
        .def_prop_ro("num_faces", [](const rrt::Mesh& mesh){ return mesh.indices.size() / 3; });

    nb::class_<rrt::Object>(m, "Object")
        .def("__init__", [](rrt::Object* object, const std::string& name, uint32_t segmentation_class){
            rrt::Object value;
            value.name = name;
            assign_segmentation_class(g_device, value, segmentation_class);
            new (object) rrt::Object(std::move(value));
        }, nb::arg("name") = "", nb::kw_only(), nb::arg("segmentation_class") = 0)
        .def_rw("name", &rrt::Object::name)
        .def_prop_rw("segmentation_class", [](const rrt::Object& object){ return object.segmentation_class; },
                     [](rrt::Object& object, uint32_t id){ assign_segmentation_class(g_device, object, id); })
        .def("assign_segmentation_class", [](rrt::Object& object, uint32_t id, const std::string& taxonomy, const std::map<uint32_t, std::string>& classes){
            assign_segmentation_class(g_device, object, id, make_taxonomy(taxonomy, classes));
        }, nb::arg("id"), nb::kw_only(), nb::arg("taxonomy") = "", nb::arg("classes") = std::map<uint32_t, std::string>{},
           "Assign one class and its taxonomy before init; omitted taxonomy selects unnamed numeric classes.")
        .def("remap_segmentation_classes", &remap_labels<rrt::Object>, nb::arg("mapping"), nb::kw_only(), nb::arg("taxonomy") = "", nb::arg("classes") = std::map<uint32_t, std::string>{})
        .def_prop_ro("segmentation_class_valid", [](const rrt::Object& object){ return object.segmentation_class_valid; })
        .def_prop_ro("segmentation_taxonomy", [](const rrt::Object& object){ return object.segmentation_taxonomy ? object.segmentation_taxonomy->name : std::string{}; })
        .def_prop_ro("segmentation_classes", [](const rrt::Object& object){ return object.segmentation_taxonomy ? object.segmentation_taxonomy->classes : std::map<uint32_t, std::string>{}; })
        .def("add_mesh", [](rrt::Object& object, const rrt::Mesh& mesh){ object.meshes.push_back(mesh); })
        .def("add_light", [](rrt::Object& object, const rrt::SceneLight& light){ object.lights.push_back(light); })
        .def_prop_ro("num_meshes", [](const rrt::Object& object){ return object.meshes.size(); });

    m.def("_primitive_box", [](Vec3 size, Vec3 color){
        using rlt::make_box;
        return make_box(g_device, size.data(), color.data());
    }, nb::arg("size"), nb::arg("color") = Vec3{0.8f, 0.8f, 0.8f});

    nb::class_<rrt::ObjectAssembly>(m, "ObjectAssembly")
        .def(nb::init<>())
        .def_prop_ro("num_objects", [](const rrt::ObjectAssembly& assembly){ return assembly.objects.size(); })
        .def_prop_ro("segmentation_taxonomy", &taxonomy_name<rrt::ObjectAssembly>)
        .def_prop_ro("segmentation_classes", &class_names<rrt::ObjectAssembly>)
        .def_prop_ro("num_parts", [](const rrt::ObjectAssembly& assembly){ return assembly.parts.size(); })
        .def("object_name", [](const rrt::ObjectAssembly& assembly, size_t index){ return assembly.objects.at(index).name; })
        .def("object_names", [](const rrt::ObjectAssembly& assembly){
            std::vector<std::string> names;
            for(const auto& object : assembly.objects){ names.push_back(object.name); }
            return names;
        })
        .def("segmentation_class", [](const rrt::ObjectAssembly& assembly, size_t index){ return assembly.objects.at(index).segmentation_class; })
        .def("set_segmentation_class", [](rrt::ObjectAssembly& assembly, size_t index, uint32_t segmentation_class){
            assign_segmentation_class(g_device, assembly, index, segmentation_class);
        })
        .def("remap_segmentation_classes", &remap_labels<rrt::ObjectAssembly>, nb::arg("mapping"), nb::kw_only(), nb::arg("taxonomy") = "", nb::arg("classes") = std::map<uint32_t, std::string>{})
        .def("add_part", [](rrt::ObjectAssembly& assembly, const rrt::Object& object, Transform transform, std::optional<nb::object> parent){
            float values[12];
            extract_transform(transform, values);
            const size_t parent_index = parent.has_value() ? part_index(assembly, *parent) : rrt::ObjectAssembly::Part::NO_PARENT;
            const size_t index = rlt::add(g_device, assembly, object, values);
            assembly.parts[index].parent = parent_index;
            return index;
        }, nb::arg("object"), nb::arg("transform"), nb::arg("parent").none() = nb::none(), "Append a part: geometry in the part frame, placed by transform within the assembly; its joint moves it (and its children) relative to parent, an earlier part (index or object name).")
        .def("set_joint", [](rrt::ObjectAssembly& assembly, nb::object part, const std::string& type, Vec3 axis, Vec3 pivot, size_t coordinate){
            rlt::hyperlux::Joint joint;
            joint.type = parse_joint_type(type);
            std::memcpy(joint.axis, axis.data(), sizeof(joint.axis));
            std::memcpy(joint.pivot, pivot.data(), sizeof(joint.pivot));
            joint.coordinate = coordinate;
            const float norm = std::sqrt(axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2]);
            if(joint.type != rlt::hyperlux::Joint::Type::FIXED && (!rlt::hyperlux::is_finite(joint.axis, 3) || !rlt::hyperlux::is_finite(joint.pivot, 3) || !std::isfinite(norm) || norm <= 0)){
                throw std::invalid_argument("hyperlux: a joint needs a finite nonzero axis and a finite pivot");
            }
            assembly.parts[part_index(assembly, part)].joint = joint;
        }, nb::arg("part"), nb::arg("type"), nb::kw_only(), nb::arg("axis") = Vec3{0, 0, 1}, nb::arg("pivot") = Vec3{0, 0, 0}, nb::arg("coordinate") = 0,
           "Articulate a part (index or object name) relative to its parent in its own frame: \"revolute\" turns coordinates[coordinate] radians about axis through pivot, \"prismatic\" slides coordinates[coordinate] metres along axis, \"fixed\" (the default) holds it.")
        .def("joint", [](const rrt::ObjectAssembly& assembly, nb::object part){
            const auto& joint = assembly.parts[part_index(assembly, part)].joint;
            return nb::make_tuple(joint_type_name(joint.type), make_owned_array(joint.axis, {3}), make_owned_array(joint.pivot, {3}), joint.coordinate);
        }, nb::arg("part"), "(type, axis, pivot, coordinate) of a part (index or object name).")
        .def_prop_ro("num_coordinates", [](const rrt::ObjectAssembly& assembly){ return rlt::num_coordinates(g_device, assembly); })
        .def("part", [](const rrt::ObjectAssembly& assembly, size_t index){
            const auto& part = assembly.parts.at(index);
            return nb::make_tuple(part.object, make_owned_array(part.transform, {3, 4}));
        })
        .def("part_parent", [](const rrt::ObjectAssembly& assembly, size_t index){
            const auto& part = assembly.parts.at(index);
            return part.parent == rrt::ObjectAssembly::Part::NO_PARENT ? (int64_t)-1 : (int64_t)part.parent;
        }, "The enclosing part of a nested GLB node selection, -1 for a root part.")
        .def("object_bounds", [](const rrt::ObjectAssembly& assembly, size_t index){
            const auto& object = assembly.objects.at(index);
            float low[3] = {0, 0, 0}, high[3] = {0, 0, 0};
            bool first = true;
            for(const auto& mesh : object.meshes){
                for(size_t vertex = 0; vertex + 2 < mesh.vertices.size(); vertex += 3){
                    for(unsigned axis = 0; axis < 3; axis++){
                        const float value = mesh.vertices[vertex + axis];
                        low[axis] = first || value < low[axis] ? value : low[axis];
                        high[axis] = first || value > high[axis] ? value : high[axis];
                    }
                    first = false;
                }
            }
            if(first){
                throw std::invalid_argument("hyperlux: the object has no geometry");
            }
            return nb::make_tuple(make_owned_array(low, {3}), make_owned_array(high, {3}));
        }, "Axis-aligned bounds of an object's geometry in its part frame, e.g. to place a pivot at a hub.");

    nb::class_<rrt::AssetPool>(m, "AssetPool")
        .def(nb::init<>())
        .def("add_assembly", [](rrt::AssetPool& pool, const rrt::ObjectAssembly& assembly){
            if(!rlt::can_add(g_device, pool, assembly)){
                throw std::invalid_argument("hyperlux: an asset assembly needs at least one part, finite part frames, parents listed before their children and joint coordinates 0..num_coordinates-1 each driving a joint");
            }
            return rlt::add(g_device, pool, assembly).index;
        })
        .def("add_object", [](rrt::AssetPool& pool, const rrt::Object& object){ return rlt::add(g_device, pool, object).index; })
        .def("add_mesh", [](rrt::AssetPool& pool, const rrt::Mesh& mesh){ return rlt::add(g_device, pool, mesh).index; })
        .def_prop_ro("num_assets", [](const rrt::AssetPool& pool){ return pool.assemblies.size(); })
        .def_prop_ro("segmentation_taxonomy", &taxonomy_name<rrt::AssetPool>)
        .def_prop_ro("segmentation_classes", &class_names<rrt::AssetPool>)
        .def("object_segmentation_class", [](const rrt::AssetPool& pool, size_t asset, size_t object){
            return pool.assemblies.at(asset).objects.at(object).segmentation_class;
        })
        .def("set_object_segmentation_class", [](rrt::AssetPool& pool, size_t asset, size_t object, uint32_t id){
            assign_segmentation_class(g_device, pool, asset, object, id);
        })
        .def("remap_segmentation_classes", &remap_labels<rrt::AssetPool>, nb::arg("mapping"), nb::kw_only(), nb::arg("taxonomy") = "", nb::arg("classes") = std::map<uint32_t, std::string>{})
        .def("remap_asset_segmentation_classes", [](rrt::AssetPool& pool, size_t asset, const std::map<uint32_t, uint32_t>& mapping, const std::string& taxonomy, const std::map<uint32_t, std::string>& classes){
            remap_labels(pool.assemblies.at(asset), mapping, taxonomy, classes);
        }, nb::arg("asset"), nb::arg("mapping"), nb::kw_only(), nb::arg("taxonomy") = "", nb::arg("classes") = std::map<uint32_t, std::string>{});

    nb::class_<SceneBundle>(m, "Scene")
        .def(nb::init<>())
        .def("_load", [](SceneBundle& bundle, const std::string& path, int fidelity, bool rgb, bool preserve_instances){
            bool success;
            {
                nb::gil_scoped_release release;
                success = preserve_instances
                    ? load_dispatch(bundle, path, fidelity, rgb, rlt::Mode<rlt::mode::hyperlux::SceneRoots<>>{})
                    : load_dispatch(bundle, path, fidelity, rgb);
            }
            if(!success){
                throw std::runtime_error("hyperlux: failed to load scene from " + path);
            }
        }, nb::arg("path"), nb::arg("fidelity") = 2, nb::arg("rgb") = true, nb::arg("preserve_instances") = false)
        .def("add_object", [](SceneBundle& bundle, const rrt::Object& object, nb::object transform){
            // composed geometry has no artifact identity: derived annotations must not hit the loaded scene's cache entries
            bundle.metadata.content_hash.clear();
            if(transform.is_none()){
                return rlt::add(g_device, bundle.scene, object);
            }
            float values[12];
            extract_transform(nb::cast<Transform>(transform), values);
            return rlt::add(g_device, bundle.scene, object, values);
        }, nb::arg("object"), nb::arg("transform") = nb::none())
        .def("add_mesh", [](SceneBundle& bundle, const rrt::Mesh& mesh){
            bundle.metadata.content_hash.clear();
            return rlt::add(g_device, bundle.scene, mesh);
        })
        .def("add_assembly", [](SceneBundle& bundle, const rrt::ObjectAssembly& assembly, nb::object transform){
            bundle.metadata.content_hash.clear();
            rrt::Placement placement;
            if(transform.is_none()){
                placement = rlt::add(g_device, bundle.scene, assembly);
            }
            else {
                float values[12];
                extract_transform(nb::cast<Transform>(transform), values);
                placement = rlt::add(g_device, bundle.scene, assembly, values);
            }
            return nb::make_tuple(placement.first_instance, placement.num_instances);
        }, nb::arg("assembly"), nb::arg("transform") = nb::none())
        .def("add_light", [](SceneBundle& bundle, const rrt::SceneLight& light){ bundle.scene.lights.push_back(light); })
        .def("set_environment", [](SceneBundle& bundle, Vec3 ambient, Vec3 background){
            const auto valid_component = [](float value){
                // Bit inspection keeps NaN/Inf validation effective under -ffast-math.
                uint32_t bits;
                static_assert(sizeof(bits) == sizeof(value));
                std::memcpy(&bits, &value, sizeof(bits));
                volatile uint32_t representation = bits;
                return (representation & 0x7f800000u) != 0x7f800000u && value >= 0.0f;
            };
            for(int component = 0; component < 3; component++){
                if(!valid_component(ambient[component]) || !valid_component(background[component])){
                    throw std::invalid_argument("hyperlux: environment colors must be finite and nonnegative");
                }
            }
            auto& environment = bundle.scene.environment;
            environment.mode = rrt::Scene::Environment::Mode::SOLID;
            for(int component = 0; component < 3; component++){
                environment.ambient[component] = ambient[component];
                environment.horizon[component] = background[component];
            }
        }, nb::kw_only(), nb::arg("ambient") = Vec3{0.1f, 0.1f, 0.1f}, nb::arg("background") = Vec3{0.0f, 0.0f, 0.0f},
           "Set linear RGB ambient illumination (high/veryhigh) and a solid background before Renderer.init().")
        .def_prop_ro("num_objects", [](const SceneBundle& bundle){ return bundle.scene.objects.size(); })
        .def_prop_ro("num_instances", [](const SceneBundle& bundle){ return bundle.scene.instances.size(); })
        .def_prop_ro("num_lights", [](const SceneBundle& bundle){ return bundle.scene.lights.size(); })
        .def_prop_ro("segmentation_taxonomy", [](const SceneBundle& bundle){ return taxonomy_name(bundle.scene); })
        .def_prop_ro("segmentation_classes", [](const SceneBundle& bundle){ return class_names(bundle.scene); })
        .def("object_name", [](const SceneBundle& bundle, size_t index){ return bundle.scene.objects.at(index).name; })
        .def("object_segmentation_class", [](const SceneBundle& bundle, size_t index){ return bundle.scene.objects.at(index).segmentation_class; })
        .def("set_object_segmentation_class", [](SceneBundle& bundle, size_t index, uint32_t segmentation_class){
            assign_segmentation_class(g_device, bundle.scene, index, segmentation_class);
        })
        .def("remap_segmentation_classes", [](SceneBundle& bundle, const std::map<uint32_t, uint32_t>& mapping, const std::string& taxonomy, const std::map<uint32_t, std::string>& classes){
            remap_labels(bundle.scene, mapping, taxonomy, classes);
        }, nb::arg("mapping"), nb::kw_only(), nb::arg("taxonomy") = "", nb::arg("classes") = std::map<uint32_t, std::string>{})
        .def("instance_object", [](const SceneBundle& bundle, size_t index){ return bundle.scene.instances.at(index).object; })
        .def("instance_objects", [](const SceneBundle& bundle){
            std::vector<size_t> objects;
            for(const auto& instance : bundle.scene.instances){ objects.push_back(instance.object); }
            return objects;
        })
        .def("instance_transform", [](const SceneBundle& bundle, size_t index){
            return make_owned_array(bundle.scene.instances.at(index).transform, {3, 4});
        });

    m.def("load_object", [](const std::string& path, int fidelity, bool rgb){
        rrt::Object object;
        bool success;
        {
            nb::gil_scoped_release release;
            success = load_dispatch(object, path, fidelity, rgb);
        }
        if(!success){
            throw std::runtime_error("hyperlux: failed to load object from " + path);
        }
        return object;
    }, nb::arg("path"), nb::arg("fidelity") = 2, nb::arg("rgb") = true);

    m.def("load_assembly", [](const std::string& path, int fidelity, bool rgb, const std::vector<std::string>& part_nodes){
        rrt::ObjectAssembly assembly;
        bool success;
        {
            nb::gil_scoped_release release;
            success = part_nodes.empty() ? load_dispatch(assembly, path, fidelity, rgb) : load_dispatch(assembly, path, fidelity, rgb, part_nodes);
        }
        if(!success){
            throw std::runtime_error("hyperlux: failed to load assembly from " + path);
        }
        return assembly;
    }, nb::arg("path"), nb::arg("fidelity") = 2, nb::arg("rgb") = true, nb::arg("part_nodes") = std::vector<std::string>{});

    m.def("make_camera", [](Vec3 position, Vec3 look_at, Vec3 up, float fov, float aspect){
        rrt::Camera<float> camera = rlt::make_camera_data(position.data(), look_at.data(), up.data(), fov, aspect);
        return make_owned_array(camera.pos, {4, 3});
    }, nb::arg("position"), nb::arg("look_at"), nb::arg("up"), nb::arg("fov"), nb::arg("aspect"));

    m.def("make_transform", [](Vec3 position, Vec4 orientation_wxyz){
        float values[12];
        rlt::make_transform(position.data(), orientation_wxyz.data(), values);
        return make_owned_array(values, {3, 4});
    }, nb::arg("position"), nb::arg("orientation_wxyz") = Vec4{1.0f, 0.0f, 0.0f, 0.0f});

    m.def("compose_transforms", [](Transform a, Transform b){
        float a_values[12], b_values[12], out[12];
        extract_transform(a, a_values);
        extract_transform(b, b_values);
        rlt::compose_transforms(a_values, b_values, out);
        return make_owned_array(out, {3, 4});
    }, nb::arg("a"), nb::arg("b"));

    using FreeSpaceParameters = rlt::hyperlux::datasets::annotations::FreeSpaceParameters<float, DEVICE::index_t>;
    const FreeSpaceParameters free_space_defaults{};
    nb::class_<FreeSpaceParameters>(m, "FreeSpaceParameters", "Acceptance and scoring of the free-space annotation scan (rl_tools::hyperlux::datasets::annotations); the defaults are the C++ defaults and part of the cache identity.")
        .def("__init__", [](FreeSpaceParameters* parameters, float min_clearance, size_t max_candidates_tested, size_t min_required_positions, float hit_ratio_threshold, float average_distance_threshold, float near_hit_distance, float forward_open_minimum, float forward_open_maximum, float score_weight_hit_ratio, float score_weight_average_distance, float score_weight_near_ratio, float score_forward_open_bonus){
            new (parameters) FreeSpaceParameters{};
            parameters->min_clearance = min_clearance;
            parameters->max_candidates_tested = max_candidates_tested;
            parameters->min_required_positions = min_required_positions;
            parameters->hit_ratio_threshold = hit_ratio_threshold;
            parameters->average_distance_threshold = average_distance_threshold;
            parameters->near_hit_distance = near_hit_distance;
            parameters->forward_open_minimum = forward_open_minimum;
            parameters->forward_open_maximum = forward_open_maximum;
            parameters->score_weight_hit_ratio = score_weight_hit_ratio;
            parameters->score_weight_average_distance = score_weight_average_distance;
            parameters->score_weight_near_ratio = score_weight_near_ratio;
            parameters->score_forward_open_bonus = score_forward_open_bonus;
        }, nb::kw_only(),
           nb::arg("min_clearance") = free_space_defaults.min_clearance,
           nb::arg("max_candidates_tested") = free_space_defaults.max_candidates_tested,
           nb::arg("min_required_positions") = free_space_defaults.min_required_positions,
           nb::arg("hit_ratio_threshold") = free_space_defaults.hit_ratio_threshold,
           nb::arg("average_distance_threshold") = free_space_defaults.average_distance_threshold,
           nb::arg("near_hit_distance") = free_space_defaults.near_hit_distance,
           nb::arg("forward_open_minimum") = free_space_defaults.forward_open_minimum,
           nb::arg("forward_open_maximum") = free_space_defaults.forward_open_maximum,
           nb::arg("score_weight_hit_ratio") = free_space_defaults.score_weight_hit_ratio,
           nb::arg("score_weight_average_distance") = free_space_defaults.score_weight_average_distance,
           nb::arg("score_weight_near_ratio") = free_space_defaults.score_weight_near_ratio,
           nb::arg("score_forward_open_bonus") = free_space_defaults.score_forward_open_bonus)
        .def_rw("min_clearance", &FreeSpaceParameters::min_clearance)
        .def_rw("max_candidates_tested", &FreeSpaceParameters::max_candidates_tested)
        .def_rw("min_required_positions", &FreeSpaceParameters::min_required_positions)
        .def_rw("hit_ratio_threshold", &FreeSpaceParameters::hit_ratio_threshold)
        .def_rw("average_distance_threshold", &FreeSpaceParameters::average_distance_threshold)
        .def_rw("near_hit_distance", &FreeSpaceParameters::near_hit_distance)
        .def_rw("forward_open_minimum", &FreeSpaceParameters::forward_open_minimum)
        .def_rw("forward_open_maximum", &FreeSpaceParameters::forward_open_maximum)
        .def_rw("score_weight_hit_ratio", &FreeSpaceParameters::score_weight_hit_ratio)
        .def_rw("score_weight_average_distance", &FreeSpaceParameters::score_weight_average_distance)
        .def_rw("score_weight_near_ratio", &FreeSpaceParameters::score_weight_near_ratio)
        .def_rw("score_forward_open_bonus", &FreeSpaceParameters::score_forward_open_bonus);
    m.def("default_annotation_cache_directory", &rlt::hyperlux::datasets::annotations::default_cache_directory);
}

