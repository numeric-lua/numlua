--
-- N-D shuffle/permutation along axes and show_config modes.
--

local numlua = require("numlua")

test("random.shuffle supports N-D arrays and axes", function()
  numlua.random.seed(301)
  local t = numlua.array({ { 1, 2 }, { 3, 4 }, { 5, 6 } },
    { dtype = "int64" })
  local original = t:totable()
  assert_true(numlua.random.shuffle(t, 1) == t)
  local rows = t:totable()
  table.sort(rows, function(a, b) return a[1] < b[1] end)
  assert_near(rows, original, 0)
  local cols = numlua.array({ { 1, 2, 3, 4 }, { 5, 6, 7, 8 } },
    { dtype = "int64" })
  numlua.random.seed(302)
  local before = cols:totable()
  numlua.random.shuffle(cols, 2)
  local after = cols:totable()
  assert_near(before[1], { 1, 2, 3, 4 }, 0)
  for index = 1, 4 do
    local old = after[1][index]
    assert_eq(after[2][index], before[2][old])
  end
  assert_error(function() numlua.random.shuffle(cols, 0) end, "non-zero")
  assert_error(function() numlua.random.shuffle(cols, 3) end, "out of range")
end)

test("random.permutation supports N-D arrays and axes", function()
  local source = numlua.array({ { 1, 2, 3 }, { 4, 5, 6 } },
    { dtype = "int64" })
  numlua.random.seed(303)
  local perm = numlua.random.permutation(source, 2)
  assert_near(perm:sizes(), { 2, 3 })
  assert_tensor(source, { { 1, 2, 3 }, { 4, 5, 6 } })
  local row1 = perm:totable()[1]
  table.sort(row1)
  assert_near(row1, { 1, 2, 3 }, 0)
  local row2 = perm:totable()[2]
  table.sort(row2)
  assert_near(row2, { 4, 5, 6 }, 0)
  local identity = numlua.random.permutation(4)
  assert_near(identity:sizes(), { 4 })
  assert_error(function()
    numlua.random.permutation(source, 3)
  end, "out of range")
end)

test("Generator.shuffle supports axes", function()
  local g1 = numlua.random.default_rng(304)
  local g2 = numlua.random.default_rng(304)
  local t1 = numlua.arange(12, { dtype = "int64" }):reshape({ 3, 4 })
  local t2 = t1:clone()
  g1:shuffle(t1, 2)
  g2:shuffle(t2, 2)
  assert_tensor(t1, t2:totable())
  assert_near(t1:sizes(), { 3, 4 })
  local rows = t1:totable()
  local sorted = rows[1]
  table.sort(sorted)
  assert_near(sorted, { 0, 1, 2, 3 }, 0)
  assert_error(function() g1:shuffle(t1, 0) end, "non-zero")
end)

test("Generator.permutation supports axes", function()
  local rng = numlua.random.default_rng(305)
  local source = numlua.array({ { 1, 2, 3 }, { 4, 5, 6 } },
    { dtype = "int64" })
  local perm = rng:permutation(source, 2)
  assert_near(perm:sizes(), { 2, 3 })
  local source_copy = source:clone()
  local again = rng:permutation(source_copy, 2)
  assert_near(again:sizes(), { 2, 3 })
  local values = rng:permutation(5):totable()
  table.sort(values)
  assert_near(values, { 1, 2, 3, 4, 5 }, 0)
  assert_error(function() rng:permutation(source, 3) end, "out of range")
end)

test("show_config supports dicts and stdout modes", function()
  local info = numlua.show_config("dicts")
  assert_eq(info.numlua_version, numlua.VERSION)
  local printed = {}
  local original = print
  print = function(...)
    printed[#printed + 1] = tostring(select(1, ...))
  end
  local stdout_info = numlua.show_config("stdout")
  print = original
  assert_eq(stdout_info.numlua_version, numlua.VERSION)
  assert_true(#printed >= 2)
  assert_error(function() numlua.show_config("bad") end, "dicts")
end)
