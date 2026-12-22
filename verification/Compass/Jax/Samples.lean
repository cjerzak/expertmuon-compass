module

public import Compass.Jax.Generated

/-! Exact input values of the small CPU checks, emitted by jax_bridge/observe.py. -/

@[expose] public section
noncomputable section
namespace Compass.Jax.Samples

def step := packed (E := Fin 1) (m := 1) (n := 1) (nominal 1 1)
  (fun _ => Matrix.of fun _ _ => 1)
  (fun _ => Matrix.of fun _ _ => 0)
  (fun _ => Matrix.of fun _ _ => 1)
  ![true]
  (1 / 8)
  (scheduledStrength (1 / 8) (1 / 4))

def wide := packed (E := Fin 1) (m := 2) (n := 4) (nominal 2 4)
  (fun _ => Matrix.of fun _ _ => 0)
  (fun e => Matrix.of fun i j => ![![![4, 0, 0, 0], ![0, 3, 0, 0]]] e i j)
  (fun _ => Matrix.of fun _ _ => 1)
  ![true]
  (1 / 8)
  constantStrength

def tall := packed (E := Fin 1) (m := 4) (n := 2) (nominal 4 2)
  (fun _ => Matrix.of fun _ _ => 0)
  (fun e => Matrix.of fun i j => ![![![4, 0], ![0, 3], ![0, 0], ![0, 0]]] e i j)
  (fun _ => Matrix.of fun _ _ => 1)
  ![true]
  (1 / 8)
  constantStrength

def gates := factors (E := Fin 3) (m := 2) (n := 1) (nominal 2 1)
  (fun e => Matrix.of fun i j => ![![![3], ![4]], ![![3], ![4]], ![![3], ![4]]] e i j)
  (fun e => Matrix.of fun i j => ![![![4], ![-3]], ![![3], ![4]], ![![99], ![99]]] e i j)
  ![true, true, false]
  1

def floor := factors (E := Fin 1) (m := 1) (n := 1) (nominal 1 1)
  (fun _ => Matrix.of fun _ _ => (1 / 36028797018963968))
  (fun _ => Matrix.of fun _ _ => 0)
  ![true]
  1

def tiny := factors (E := Fin 1) (m := 1) (n := 1) (nominal 1 1)
  (fun _ => Matrix.of fun _ _ => (1 / 1208925819614629174706176))
  (fun _ => Matrix.of fun _ _ => 0)
  ![true]
  1

end Compass.Jax.Samples
