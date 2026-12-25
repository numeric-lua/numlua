--
-- average keepdims, iqr axis tables, meshgrid promotion, show_runtime mode,
-- and bool dtype alias.
--

local numlua = require("numlua")

test("average supports keepdims for all axis modes", function()
  local t = numlua.array({ { 1, 2, 3 }, { 4, 5, 6 } },
    { dtype = "float64" })
  local all = numlua.average(t, nil, nil, false, true)
  assert_near(all:sizes(), { 1, 1 })
  assert_near(all:get(1, 1), 3.5, 1e-9)
  local rows = numlua.average(t, 2, nil, false, true)
  assert_near(rows:sizes(), { 2, 1 })
  assert_near(rows:get(1, 1), 2, 1e-9)
  local table_value, count = numlua.average(t, { 1, 2 }, nil, true, true)
  assert_near(table_value:sizes(), { 1, 1 })
  assert_near(table_value:get(1, 1), 3.5, 1e-9)
  assert_near(count:get(1, 1), 6, 1e-9)
  local weights = numlua.array({ { 1, 1, 1 }, { 1, 1, 0 } },
    { dtype = "float64" })
  local weighted = numlua.average(t, 2, weights, false, true)
  assert_near(weighted:sizes(), { 2, 1 })
  assert_near(weighted:get(1, 1), 2, 1e-9)
  local wtable, denom = numlua.average(t, { 1, 2 }, weights, true, true)
  assert_near(wtable:sizes(), { 1, 1 })
  assert_near(wtable:get(1, 1), 3, 1e-9)
  assert_near(denom:get(1, 1), 5, 1e-9)
  assert_error(function()
    numlua.average(t, 2, nil, false, "yes")
  end, "boolean")
end)

test("iqr supports axis tables", function()
  local t = numlua.arange(24, { dtype = "float64" }):reshape({ 2, 3, 4 })
  local values = numlua.iqr(t, { 1, 3 })
  assert_near(values:sizes(), { 3 })
  local keep = numlua.iqr(t, { 1, 3 }, true)
  assert_near(keep:sizes(), { 1, 3, 1 })
  assert_true(values:get(1) > 0)
  assert_error(function() numlua.iqr(t, { 1, 1 }) end, "repeated axis")
end)

test("meshgrid promotes mixed input dtypes", function()
  local grids = numlua.meshgrid(
    numlua.array({ 1, 2 }, { dtype = "int64" }),
    numlua.array({ 3.5, 4.5 }, { dtype = "float64" }))
  assert_dtype(grids[1], "float64")
  assert_dtype(grids[2], "float64")
  assert_tensor(grids[1], { { 1, 2 }, { 1, 2 } })
  local bool_grid = numlua.meshgrid(
    numlua.array({ true }, { dtype = "bool" }),
    numlua.array({ 2 }, { dtype = "int64" }))
  assert_eq(bool_grid[1]:dtype(), bool_grid[2]:dtype())
  local sparse = numlua.meshgrid(
    numlua.array({ 1, 2 }, { dtype = "float32" }),
    numlua.array({ 3 }, { dtype = "float64" }),
    { sparse = true, copy = false })
  assert_dtype(sparse[1], "float64")
  assert_dtype(sparse[2], "float64")
end)

test("show_runtime supports dicts and stdout modes", function()
  local info = numlua.show_runtime("dicts")
  assert_true(type(info.lua_version) == "string")
  local printed = {}
  local original = print
  print = function(...)
    local parts = {}
    for index = 1, select("#", ...) do
      parts[index] = tostring(select(index, ...))
    end
    printed[#printed + 1] = table.concat(parts, " ")
  end
  local stdout_info = numlua.show_runtime("stdout")
  print = original
  assert_eq(stdout_info.lua_version, info.lua_version)
  assert_true(#printed >= 3)
  assert_error(function() numlua.show_runtime("bad") end, "dicts")
end)

test("bool dtype alias is exposed", function()
  assert_eq(numlua.bool, "bool")
  local t = numlua.array({ true, false }, { dtype = numlua.bool })
  assert_eq(t:dtype(), "bool")
  assert_tensor(t, { true, false })
end)
