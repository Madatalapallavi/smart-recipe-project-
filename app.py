from flask import Flask, request, render_template, send_from_directory, url_for, abort
import numpy as np
import pickle
import pandas as pd
import os
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

# Load TF-IDF vectorizer
with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

# Load updated recipes dataset
df = pd.read_csv("recipes.csv")

# Dataset path
DATASET_PATH = os.path.abspath("dataset/food-101/images")

@app.route('/')
def index():
    return render_template("index.html")

@app.route('/get_recipe', methods=["POST"])
def get_recipe():
    try:
        print("\n🟢 Received a request to /get_recipe")
        ingredients = request.form.get("ingredients", "").strip()
        diet = request.form.get("diet", "all").strip().lower()
        print(f"📝 User Input: {ingredients}, Diet Preference: {diet}")

        X_input = vectorizer.transform([ingredients])
        similarities = cosine_similarity(X_input, vectorizer.transform(df["ingredients"]))[0]
        top_indices = np.argsort(similarities)[-3:][::-1]

        recipes = []
        for idx in top_indices:
            if 0 <= idx < len(df):
                recommended_recipe = df.iloc[idx]["recipe"]
                recommended_image = df.iloc[idx]["image_url"]
                recommended_ingredients = df.iloc[idx]["ingredients"]
                dietary = df.iloc[idx].get("dietary", "all").lower()

                recommended_ingredients = ", ".join(sorted(set(recommended_ingredients.split(", "))))

                if diet != "all" and dietary != diet:
                    continue

                image_parts = recommended_image.split("/")[-2:]
                local_image_path = os.path.join(DATASET_PATH, *image_parts)
                if not os.path.exists(local_image_path):
                    recommended_image = url_for("static", filename="images/default.jpg")
                else:
                    recommended_image = url_for("serve_image", category=image_parts[0], filename=image_parts[1])

                recipes.append({
                    "title": recommended_recipe,
                    "image_url": recommended_image,
                    "ingredients": recommended_ingredients,
                    "dietary": dietary
                })

        if not recipes:
            return render_template("result.html", error="❌ No matching recipes found.")

        return render_template("result.html", recipes=recipes)
    
    except Exception as e:
        print(f"❌ Error in /get_recipe: {e}")
        return render_template("result.html", error=f"❌ Error: {str(e)}")

@app.route('/dataset/food-101/images/<category>/<filename>')
def serve_image(category, filename):
    """ Serve image files from the dataset directory """
    image_dir = os.path.join(DATASET_PATH, category)
    image_path = os.path.join(image_dir, filename)
    if os.path.exists(image_path):
        return send_from_directory(image_dir, filename)
    return abort(404, description="Image not found")

@app.route('/process/<recipe_name>')
def view_process(recipe_name):
    """ Display cooking process for a recipe """
    formatted_name = recipe_name.replace("_", " ").strip().lower()
    df["recipe_normalized"] = df["recipe"].str.replace("_", " ").str.strip().str.lower()
    recipe_data = df[df["recipe_normalized"] == formatted_name]
    
    if not recipe_data.empty:
        process_steps = recipe_data.iloc[0]["instructions"].split(" | ")
    else:
        process_steps = ["❌ No instructions available for this recipe."]
    
    return render_template("process.html", recipe_name=recipe_name, process=process_steps)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
