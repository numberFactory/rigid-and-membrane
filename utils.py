import numpy as np
import os
from enum import Enum
import json

abs_path = os.path.dirname(os.path.abspath(__file__))


class SystemSize(Enum):
    TINY = "tiny"
    SMALL = "small"
    LARGE = "large"
    HUGE = "huge"


def refine_hexagon_mesh(num_refinements):
    """
    Generate a triangular mesh of a regular hexagon with specified refinement level.

    Parameters:
    -----------
    num_refinements : int
        Number of refinement iterations (0 = initial coarse mesh)

    Returns:
    --------
    vertices : ndarray, shape (n_verts, 2)
        Vertex coordinates, with interior vertices first, then boundary vertices
    faces : ndarray, shape (n_faces, 3)
        Triangle connectivity (vertex indices)
    num_interior : int
        Number of interior vertices
    """
    # Create initial hexagon vertices (centered at origin, radius 1)
    angles = np.linspace(0, 2 * np.pi, 7)[:-1]  # 6 vertices
    hex_verts = np.column_stack([np.cos(angles), np.sin(angles)])

    # Add center vertex
    verts = np.vstack([[[0, 0]], hex_verts])

    # Create initial triangulation (6 triangles from center to edges)
    faces = np.array([[0, i + 1, (i + 1) % 6 + 1] for i in range(6)])

    # Refine the mesh
    for _ in range(num_refinements):
        verts, faces = subdivide_mesh(verts, faces)

    # Identify exterior vertices (boundary plus 2 rings inward)
    boundary_verts = identify_boundary_vertices(verts, faces, num_exterior_rings=2)

    # Reorder vertices: interior first, then boundary
    interior_mask = ~boundary_verts
    interior_indices = np.where(interior_mask)[0]
    boundary_indices = np.where(boundary_verts)[0]

    # Create new ordering
    new_order = np.concatenate([interior_indices, boundary_indices])
    old_to_new = np.empty(len(verts), dtype=int)
    old_to_new[new_order] = np.arange(len(verts))

    # Reorder vertices and update face indices
    verts = verts[new_order]
    faces = old_to_new[faces]

    num_interior = len(interior_indices)

    return verts, faces, num_interior


def subdivide_mesh(verts, faces):
    """
    Subdivide each triangle into 4 smaller triangles.
    """
    edges = {}
    new_verts = list(verts)

    # Find all unique edges and create midpoint vertices
    for face in faces:
        for i in range(3):
            v1, v2 = face[i], face[(i + 1) % 3]
            edge = tuple(sorted([v1, v2]))

            if edge not in edges:
                # Create midpoint vertex
                midpoint = (verts[v1] + verts[v2]) / 2
                edges[edge] = len(new_verts)
                new_verts.append(midpoint)

    new_verts = np.array(new_verts)

    # Create 4 new triangles for each old triangle
    new_faces = []
    for face in faces:
        v0, v1, v2 = face

        # Get midpoint vertex indices
        m01 = edges[tuple(sorted([v0, v1]))]
        m12 = edges[tuple(sorted([v1, v2]))]
        m20 = edges[tuple(sorted([v2, v0]))]

        # Create 4 new triangles
        new_faces.append([v0, m01, m20])
        new_faces.append([v1, m12, m01])
        new_faces.append([v2, m20, m12])
        new_faces.append([m01, m12, m20])

    return new_verts, np.array(new_faces)


def identify_boundary_vertices(verts, faces, num_exterior_rings=2):
    """
    Identify which vertices are exterior (on boundary or within specified rings of boundary).

    Parameters:
    -----------
    verts : ndarray
        Vertex coordinates
    faces : ndarray
        Triangle connectivity
    num_exterior_rings : int
        Number of rings from boundary to mark as exterior (default=2)

    Returns:
    --------
    boundary_verts : ndarray of bool
        True for exterior vertices, False for interior vertices
    """
    edge_count = {}

    # Count how many times each edge appears
    for face in faces:
        for i in range(3):
            v1, v2 = face[i], face[(i + 1) % 3]
            edge = tuple(sorted([v1, v2]))
            edge_count[edge] = edge_count.get(edge, 0) + 1

    # Find boundary edges (appear only once)
    boundary_edges = {edge for edge, count in edge_count.items() if count == 1}

    # Mark initial boundary vertices
    boundary_verts = np.zeros(len(verts), dtype=bool)
    for edge in boundary_edges:
        boundary_verts[list(edge)] = True

    # Build adjacency graph
    adjacency = {i: set() for i in range(len(verts))}
    for face in faces:
        for i in range(3):
            v1, v2 = face[i], face[(i + 1) % 3]
            adjacency[v1].add(v2)
            adjacency[v2].add(v1)

    # Expand boundary inward for specified number of rings
    current_layer = set(np.where(boundary_verts)[0])

    for _ in range(num_exterior_rings - 1):
        next_layer = set()
        for v in current_layer:
            # Add all neighbors that aren't already marked as boundary
            for neighbor in adjacency[v]:
                if not boundary_verts[neighbor]:
                    next_layer.add(neighbor)

        # Mark the next layer as boundary
        for v in next_layer:
            boundary_verts[v] = True

        current_layer = next_layer

        # Stop if we've marked all vertices
        if len(current_layer) == 0:
            break

    return boundary_verts


def read_binary_file(dir, fname) -> np.ndarray:
    pos_file = dir + fname + ".bin"
    meta_file = dir + fname + "_binary_metadata.json"

    with open(meta_file, "r") as f:
        metadata = json.load(f)

    n_rows = metadata["n_rows"]
    row_size = metadata["row_size"]
    dtype = np.dtype(metadata["dtype"])

    data = np.fromfile(pos_file, dtype=dtype)
    data = data.reshape((n_rows, row_size))
    return data


def write_row_binary(out_dir, fname, row, n_blobs, out_dtype="float32") -> None:
    pos_file = out_dir + fname + ".bin"
    meta_file = out_dir + fname + "_binary_metadata.json"

    row = np.array(row, dtype=out_dtype)
    if not os.path.exists(meta_file):
        metadata = {
            "row_size": row.size,
            "N": n_blobs,
            "n_rows": 1,  # account for row about to be written
            "dtype": out_dtype,
        }
        with open(meta_file, "w") as f:
            json.dump(metadata, f, indent=4)
    else:
        with open(meta_file, "r") as f:
            metadata = json.load(f)
            metadata["n_rows"] += 1
        with open(meta_file, "w") as f:
            json.dump(metadata, f, indent=4)

    with open(pos_file, "ab") as f:
        row.tofile(f)


def load_rigid_config(file_name):
    with open(file_name, "r") as f:
        _ = f.readline()
        params = f.readline().strip().split(",")
        sep = float(params[0].split(" ")[1])
        N = int(params[1])
        rg = float(params[2])
        rh = int(params[3])
        cfg = np.loadtxt(f, delimiter=" ")
        params = {"sep": sep, "N": N, "Rg": rg, "Rh": rh}
    return cfg, params


def get_save_dir(k_bend, system_size, run_no=None):

    file_path = abs_path + f"/out/implicit/{system_size}/{k_bend}/"
    if run_no is not None:
        test_path = file_path + f"run_{run_no}/"
        if not os.path.exists(test_path):
            raise ValueError(
                f"Specified run_no {run_no} does not exist at path {test_path}"
            )
        return test_path

    run_no = 0
    test_path = file_path + f"run_{run_no}/"
    while os.path.exists(test_path):
        run_no += 1
        test_path = file_path + f"run_{run_no}/"
    os.makedirs(test_path)

    return test_path
