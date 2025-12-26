
# 🕵️‍♂️ Code Walkthrough: Key Components

This guide provides a "deep dive" into the most critical code blocks of the project, explaining **why** they were written that way.

---

## 1. Backend: The Application Lifecycle (`backend/api.py`)

We use a feature of FastAPI called **Lifespan Context Managers**.

```python
@asynccontextmanager
async def lifespan(app: FastAPI):
    # STARTUP LOGIC
    models["resnet18"] = load_model(...)
    
    yield  # The application runs here
    
    # SHUTDOWN LOGIC
    models.clear()
    torch.cuda.empty_cache()
```

### **Why do this?**
This is vastly superior to loading the model inside the predict function.
*   **BAD**: Loading the model inside `predict()` means reading 40MB+ of weights from the hard drive **every single time** a user uploads an image. This would make the app incredibly slow.
*   **GOOD**: We load the models *once* into RAM/VRAM when the server starts. The endpoint just references the memory object. This provides **instant** inference response times.

---

## 2. Frontend: The 3D Tilt Card (`TiltCard.jsx`)

The "hover tilt" effect is a clever manipulation of CSS 3D transforms based on mouse position.

```javascript
/* Simplified Logic */
const xPct = mouseX / width - 0.5; // -0.5 (left) to 0.5 (right)
const yPct = mouseY / height - 0.5; // -0.5 (top) to 0.5 (bottom)

ref.current.style.transform = `
    rotateY(${xPct * 10}deg)   // Rotate around Y-axis based on X-mouse pos
    rotateX(${yPct * -10}deg)  // Rotate around X-axis based on Y-mouse pos
    scale(1.02)
`;
```

1.  We calculate the mouse cursor's position relative to the center of the card (`-0.5` to `0.5`).
2.  We map that percentage to a rotation angle (e.g., max 10 degrees).
3.  **Critical Detail**: We utilize `transform-gpu` and `perspective-1000` in Tailwind. This forces the browser to use the Graphics Card (GPU) for rendering the animation, ensuring buttery smooth 60fps performance even on laptops.

---

## 3. Backend: Batch Prediction (`src/inference.py`)

Although the UI currently sends one image at a time, our backend is engineered for **High-Throughput Batch Processing**.

```python
def predict_batch(model, image_bytes_list, ...):
    ...
    # Stack valid tensors into a single batch block
    batch_tensor = torch.stack(valid_images).to(device) 
    
    # Process ALL images in ONE parallel GPU operation
    outputs = model(batch_tensor)
```

### **The "Parallelism" Advantage**
*   GPUs are designed to do the exact same math operation on thousands of numbers at once.
*   Sending list of 100 images through a loop: `for img in images: model(img)` takes 100x time units.
*   Sending a Tensor batch of 100 images: `model(batch)` takes roughly **1x** time unit.
*   Our code prepares for this scalability from Day 1.

---

## 4. Frontend: The "Scan Line" (`App.jsx`)

The scanning laser effect on the X-Ray is achieved purely via CSS + Framer Motion.

```javascript
<motion.div 
  className="absolute h-1 bg-cyan-400 ..."
  initial={{ top: "0%" }}
  animate={{ top: "100%" }}
  transition={{ repeat: Infinity, ease: "linear" }}
/>
```
It simply animates the `top` position of a glowing div from 0% to 100% of the container height, infinitely looping. This simple visual trick dramatically increases the "perceived sophistication" of the AI system for the user.
