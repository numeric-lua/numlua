--
-- Array-like inputs for matrix_norm/vector_norm/slogdet/lu_solve/tensorinv.
--

local numlua = require("numlua")

test("matrix_norm accepts a table", function()
  assert_near(numlua.linalg.matrix_norm({ { 1, 0 }, { 0, 2 } }):item(),
    math.sqrt(5), 1e-6)
end)

test("vector_norm accepts a table", function()
  assert_near(numlua.linalg.vector_norm({ 3, 4 }):item(), 5, 1e-6)
end)

test("slogdet accepts a table", function()
  local sign, logdet = numlua.linalg.slogdet({ { 1, 2 }, { 3, 4 } })
  assert_near(sign, -1, 1e-6)
  assert_near(logdet, math.log(2), 1e-6)
end)

test("lu_solve accepts tables", function()
  local p = numlua.array({ { 0, 0, 1 }, { 1, 0, 0 }, { 0, 1, 0 } })
  local l = numlua.array({ { 1, 0, 0 }, { 0.5, 1, 0 }, { 0.25, 0.5, 1 } })
  local u = numlua.array({ { 4, 1, 1 }, { 0, 2, 1 }, { 0, 0, 1 } })
  local x = numlua.linalg.lu_solve(p, l, u, { 1, 2, 3 })
  assert_shape(x, { 3 })
end)

test("tensorinv accepts a table", function()
  assert_shape(numlua.linalg.tensorinv({
    { 1, 0, 0, 0 }, { 0, 1, 0, 0 }, { 0, 0, 1, 0 }, { 0, 0, 0, 1 },
  }, 1), { 4, 4 })
end)
