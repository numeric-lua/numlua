--
-- Callable pad modes.
--

local numlua = require("numlua")

test("pad callable works on 1-D vectors", function()
  local padded = numlua.pad(numlua.array({ 1, 2, 3 },
    { dtype = "int64" }), 1, function(vector, before, after)
    local values = { 0 }
    for _, value in ipairs(vector:totable()) do values[#values + 1] = value end
    values[#values + 1] = 0
    return values
  end)
  assert_tensor(padded, { 0, 1, 2, 3, 0 })
end)

test("pad callable works per slice in 2-D", function()
  local values = numlua.array({ { 1, 2 }, { 3, 4 } },
    { dtype = "int64" })
  local padded = numlua.pad(values, { { 1, 0 }, { 0, 1 } },
    function(vector, before, after)
      local items = vector:totable()
      local output = {}
      for _ = 1, before do output[#output + 1] = items[1] end
      for _, value in ipairs(items) do output[#output + 1] = value end
      for _ = 1, after do output[#output + 1] = items[#items] end
      return output
    end)
  assert_tensor(padded, {
    { 1, 2, 2 }, { 1, 2, 2 }, { 3, 4, 4 },
  })
end)

test("pad callable receives before/after counts", function()
  local seen
  numlua.pad(numlua.array({ 5 }, { dtype = "int64" }), { 2, 3 },
    function(vector, before, after)
      seen = { before, after }
      local output = {}
      for _ = 1, before + vector:numel() + after do output[#output + 1] = 7 end
      return output
    end)
  assert_eq(seen[1], 2)
  assert_eq(seen[2], 3)
end)

test("pad callable supports N-D inputs", function()
  local values = numlua.zeros(2, 2, 2, { dtype = "int64" })
  local padded = numlua.pad(values, 1, function(vector)
    local output = {}
    for _ = 1, vector:numel() + 2 do output[#output + 1] = 9 end
    return output
  end)
  assert_shape(padded, { 4, 4, 4 })
  assert_eq(padded:get(1, 1, 1), 9)
end)

test("pad callable validates outputs and options", function()
  assert_error(function()
    numlua.pad(numlua.zeros(2), 1, function() return { 1 } end)
  end, "expected 4")
  assert_error(function()
    numlua.pad(numlua.zeros(2), 1, function() return {} end, 5)
  end, "does not accept")
  assert_error(function()
    numlua.pad(numlua.zeros(2), 1, function() return {} end, nil, "odd")
  end, "reflect_type")
end)
