import json
from typing import Dict, List
import numpy as np
import plotly.graph_objects as go
from gd2p import get_assets_folder

Distribution = "back_hand"  # "whole_hand" or "tip_palm"
# Constants
NUM_POINTS = 0
RADIUS = 0.012
finger_body_parts = False  

def grid_sample_surface(x1: float, x2: float, y1: float, y2: float, z: float, num_samples: int) -> np.ndarray:
    """Generate a grid of sample points on a surface."""
    num_points_per_side = int(np.sqrt(num_samples))  # Approximate square grid
    x = np.linspace(x1, x2, num_points_per_side)
    y = np.linspace(y1, y2, num_points_per_side)
    X, Y = np.meshgrid(x, y, indexing="ij")  # Create grid
    Z = np.full_like(X, z)  # Keep z constant

    samples = np.column_stack((Z.ravel(), X.ravel(), Y.ravel()))
    return samples

def generate_hemisphere_points(num_points: int, radius: float, back: bool) -> np.ndarray:
    """Generate evenly spaced points on a unit hemisphere."""
    phi = np.random.uniform(-0.6 * np.pi / 2, 0.6 * np.pi / 2, size=num_points)
    theta = np.random.uniform(0.3 * np.pi, 0.7 * np.pi, size=num_points)

    z = np.cos(theta)
    if not back:
        x = np.where(z >= 0, np.sin(theta) * np.cos(phi), np.sin(theta) * np.cos(phi))
        y = np.where(z >= 0, np.sin(theta) * np.sin(phi), np.sin(theta) * np.sin(phi))
    else:
        x = np.where(z >= 0, -np.sin(theta) * np.cos(phi), -np.sin(theta) * np.cos(phi))
        y = np.where(z >= 0, -np.sin(theta) * np.sin(phi), -np.sin(theta) * np.sin(phi))

    # Apply the desired radius
    x *= radius
    y *= radius
    z *= radius

    points = np.stack((x, y, z), axis=-1).reshape(-1, 3)
    return points

if Distribution == "whole_hand":
    # Generate points
    points = generate_hemisphere_points(NUM_POINTS, RADIUS, back=False)

    # # Scatter plot points in 3d using plotly.
    # fig = go.Figure(
    #     data=[go.Scatter3d(x=points[:, 0], y=points[:, 1], z=points[:, 2], mode="markers")]
    # )
    # fig.show()

    # Store points in dictionary.
    contact_point_dictionary: Dict[str, List[List[float]]] = {
        f"link_{num:.1f}_tip": points.tolist() for num in [3.0, 7.0, 11.0, 15.0]
    }

    NUM_PALM_POINTS = 128
    palm_points = grid_sample_surface(x1=-0.05, x2=0.05, y1=-0.095, y2=-0.005, z=0.011, num_samples=NUM_PALM_POINTS) 
    contact_point_dictionary["palm_link"] = palm_points.tolist()

    if finger_body_parts:
        NUM_FINGER_BODY_POINTS = 16
        for ii in range(16):
            if ii in [2, 3, 6, 7, 10, 11, 14, 15]:
                finger_body_parts = grid_sample_surface(x1=-0.010, x2=0.010, y1=0.001, y2=0.03, z=0.01, num_samples=NUM_FINGER_BODY_POINTS)
                contact_point_dictionary[f"link_{float(ii):.1f}"] = finger_body_parts.tolist()
            elif ii in [1, 5, 9]:
                finger_body_parts = grid_sample_surface(x1=-0.010, x2=0.010, y1=0.004, y2=0.05, z=0.01, num_samples=NUM_FINGER_BODY_POINTS)
                contact_point_dictionary[f"link_{float(ii):.1f}"] = finger_body_parts.tolist()
            else:
                contact_point_dictionary[f"link_{float(ii):.1f}"] = []
    else:
        # Attach empty set for finger body parts
        for ii in range(16):
            contact_point_dictionary[f"link_{float(ii):.1f}"] = []
elif Distribution == "back_hand":
    points = generate_hemisphere_points(NUM_POINTS, RADIUS, back=True)
    contact_point_dictionary: Dict[str, List[List[float]]] = {
        f"link_{num:.1f}_tip": points.tolist() for num in [3.0, 7.0, 11.0, 15.0]
    }

    NUM_PALM_POINTS = 128
    palm_points_bottom_part = grid_sample_surface(x1=-0.05, x2=0.05, y1=-0.095, y2=-0.005, z=-0.03, num_samples=NUM_PALM_POINTS)

    contact_point_dictionary["palm_link"] = palm_points_bottom_part.tolist()

    if finger_body_parts:
        NUM_FINGER_BODY_POINTS = 16
        for ii in range(16):
            if ii in [2, 3, 6, 7, 10, 11, 14, 15]:
                finger_body_parts = grid_sample_surface(x1=-0.010, x2=0.010, y1=0.001, y2=0.03, z=-0.01, num_samples=NUM_FINGER_BODY_POINTS)
                contact_point_dictionary[f"link_{float(ii):.1f}"] = finger_body_parts.tolist()
            elif ii in [1, 5, 9]:
                finger_body_parts = grid_sample_surface(x1=-0.010, x2=0.010, y1=0.004, y2=0.05, z=-0.01, num_samples=NUM_FINGER_BODY_POINTS)
                contact_point_dictionary[f"link_{float(ii):.1f}"] = finger_body_parts.tolist()
            else:
                contact_point_dictionary[f"link_{float(ii):.1f}"] = []
    else:
        # Attach empty set for finger body parts
        for ii in range(16):
            contact_point_dictionary[f"link_{float(ii):.1f}"] = []
               

# Save dictionary to json file.
file_name = f"allegro_hand_description/contact_points_precision_{Distribution}.json"
with open(get_assets_folder() / file_name, "w") as f:
    json.dump(contact_point_dictionary, f)
# Print the file path is saved for future reference.
print(f"Contact points saved to {file_name}")
