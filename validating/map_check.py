import pickle

# Load your mapping
with open("int_to_class.pkl", "rb") as f:
    class_names = pickle.load(f)

print("Keras internal indexing (what the model sees):")
for i, name in enumerate(class_names[:10]): # Check first 10
    print(f"Index {i} -> Folder Name: {name}")

# IMPORTANT:
# If Index 1 is Folder "10" and Index 2 is Folder "11" (Alphanumeric sort),
# but your map.txt says 1 -> ர and 2 -> ட (Numerical sort), 
# your predictions will ALWAYS be wrong!