--
-- matrix_norm axis pairs.
--

local numlua = require("numlua")

local function cube()
  return numlua.arange(1, 25, { dtype = "float64" }):reshape(2, 3, 4)
end

test("matrix_norm accepts an axis pair", function()
  local values = cube()
  local result = numlua.linalg.matrix_norm(values, "fro", false, { 1, 3 })
  assert_shape(result, { 3 })
  for index = 1, 3 do
    local expected = numlua.linalg.matrix_norm(values:select(2, index), "fro")
    assert_near(result:get(index), expected:item(), 1e-6)
  end
end)

test("matrix_norm axis pair accepts negative axes", function()
  local values = cube()
  local expected = numlua.linalg.matrix_norm(values, "fro")
  local result = numlua.linalg.matrix_norm(values, "fro", false, { -2, -1 })
  assert_true(result:equal(expected))
end)

test("matrix_norm axis pair supports keepdims", function()
  local result = numlua.linalg.matrix_norm(cube(), "fro", true, { 1, 3 })
  assert_shape(result, { 1, 3, 1 })
end)

test("matrix_norm axis pair validates axes", function()
  local values = cube()
  assert_error(function()
    numlua.linalg.matrix_norm(values, "fro", false, { 1, 1 })
  end, "unique")
  assert_error(function()
    numlua.linalg.matrix_norm(values, "fro", false, { 1, 4 })
  end, "unique")
  assert_error(function()
    numlua.linalg.matrix_norm(values, "fro", false, 1)
  end, "two-entry")
end)

test("matrix_norm axis pair supports orders", function()
  local values = cube()
  local result = numlua.linalg.matrix_norm(values, 1, false, { 1, 3 })
  for index = 1, 3 do
    local expected = numlua.linalg.matrix_norm(values:select(2, index), 1)
    assert_near(result:get(index), expected:item(), 1e-6)
  end
end)
