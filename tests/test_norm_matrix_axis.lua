--
-- linalg.norm matrix semantics with a two-axis table.
--

local numlua = require("numlua")

local function matrix()
  return numlua.array({ { 1, 2, 3 }, { 4, 5, 6 } },
    { dtype = "float64" })
end

test("norm uses Frobenius for a two-axis table", function()
  local value = numlua.linalg.norm(matrix(), "fro", { 1, 2 })
  assert_near(value:item(), math.sqrt(91), 1e-6)
  assert_near(numlua.linalg.norm(matrix(), nil, { 1, 2 }):item(),
    math.sqrt(91), 1e-6)
end)

test("norm uses matrix 1/infinity norms", function()
  assert_near(numlua.linalg.norm(matrix(), 1, { 1, 2 }):item(), 9, 1e-6)
  assert_near(numlua.linalg.norm(matrix(), math.huge, { 1, 2 }):item(),
    15, 1e-6)
end)

test("norm uses spectral/nuclear matrix orders", function()
  local spectral = numlua.linalg.norm(matrix(), 2, { 1, 2 })
  local expected = numlua.linalg.matrix_norm(matrix(), 2)
  assert_near(spectral:item(), expected:item(), 1e-6)
  local nuclear = numlua.linalg.norm(matrix(), "nuc", { 1, 2 })
  assert_near(nuclear:item(),
    numlua.linalg.matrix_norm(matrix(), "nuc"):item(), 1e-6)
end)

test("norm keeps reduced matrix axes with keepdims", function()
  local value = numlua.linalg.norm(matrix(), "fro", { 1, 2 }, true)
  assert_shape(value, { 1, 1 })
  local batched = numlua.linalg.norm(numlua.zeros(2, 3, 4), "fro",
    { 2, 3 }, true)
  assert_shape(batched, { 2, 1, 1 })
end)

test("norm validates matrix ord usage", function()
  local fro = numlua.linalg.norm(matrix(), "fro")
  assert_near(fro:item(), numlua.linalg.matrix_norm(matrix(), "fro"):item(),
    1e-9)
  assert_error(function()
    numlua.linalg.vector_norm(matrix(), "fro", { 1, 2 })
  end, "ord")
  assert_error(function()
    numlua.linalg.vector_norm(matrix(), { 1, 1 })
  end, "ord")
end)
