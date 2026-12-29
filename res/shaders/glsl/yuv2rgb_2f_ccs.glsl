#ifdef GL_ES
precision highp float;
#endif

uniform sampler2D u_t0;
uniform sampler2D u_t1;
uniform sampler2D u_t2;
uniform sampler2D u_t3;
uniform sampler2D u_t4;
uniform sampler2D u_t5;
uniform mat4      u_colormtx;
uniform vec4      u_color;
uniform float     u_blend;
uniform vec4      u_cc_params;  /* x=brightness, y=contrast, z=saturation, w=temperature (-10..+10) */
uniform vec4      u_cc_extra;   /* x=sharpen (0..1), y=gamma (-10..+10), z=vivid (0/1), w=unused */
uniform vec4      u_cc_texel;   /* x=1/width, y=1/height */

varying vec2 f_tex0, f_tex1;

vec3 cc_apply(vec3 rgb)
{
  rgb += u_cc_params.x * 0.05;
  rgb = (rgb - 0.5) * (1.0 + u_cc_params.y * 0.10) + 0.5;
  float luma = dot(rgb, vec3(0.299, 0.587, 0.114));
  rgb = mix(vec3(luma), rgb, max(1.0 + u_cc_params.z * 0.20, 0.0));
  /* TV white-point gain (D65 neutral -> D93 cool / warm arcade), 2x strength */
  float tw = u_cc_params.w * 0.20;
  rgb *= vec3(1.0 - 0.10 * tw, 1.0 - 0.02 * abs(tw), 1.0 + 0.14 * tw);
  rgb = clamp(rgb, 0.0, 1.0);
  /* Branchless gamma (2x strength, clamped [0.20, 2.00] to avoid pow(x,0) blowout) */
  float ge = clamp(1.0 - u_cc_extra.y * 0.10, 0.20, 2.00);
  rgb = clamp(pow(max(rgb, vec3(0.00001)), vec3(ge)), 0.0, 1.0);
  /* Branchless COLOUR_VIVID: saturation 1.35x around Rec.601 luma (unchanged) */
  float vl = dot(rgb, vec3(0.299, 0.587, 0.114));
  return clamp(mix(vec3(vl), rgb, 1.0 + 0.35 * u_cc_extra.z), 0.0, 1.0);
}

void main()
{
  float y1 = texture2D(u_t0, f_tex0).r;
  float n1 = texture2D(u_t0, f_tex0 + vec2(0.0, -u_cc_texel.y)).r
           + texture2D(u_t0, f_tex0 + vec2(0.0,  u_cc_texel.y)).r
           + texture2D(u_t0, f_tex0 + vec2(-u_cc_texel.x, 0.0)).r
           + texture2D(u_t0, f_tex0 + vec2( u_cc_texel.x, 0.0)).r;
  y1 = clamp(y1 + u_cc_extra.x * (y1 - n1 * 0.25), 0.0, 1.0);

  float y2 = texture2D(u_t3, f_tex1).r;
  float n2 = texture2D(u_t3, f_tex1 + vec2(0.0, -u_cc_texel.y)).r
           + texture2D(u_t3, f_tex1 + vec2(0.0,  u_cc_texel.y)).r
           + texture2D(u_t3, f_tex1 + vec2(-u_cc_texel.x, 0.0)).r
           + texture2D(u_t3, f_tex1 + vec2( u_cc_texel.x, 0.0)).r;
  y2 = clamp(y2 + u_cc_extra.x * (y2 - n2 * 0.25), 0.0, 1.0);

  vec3 rgb1 = vec3(u_colormtx * vec4(y1,
                                     texture2D(u_t1, f_tex0).r,
                                     texture2D(u_t2, f_tex0).r,
                                     1.0));

  vec3 rgb2 = vec3(u_colormtx * vec4(y2,
                                     texture2D(u_t4, f_tex1).r,
                                     texture2D(u_t5, f_tex1).r,
                                     1.0));

  gl_FragColor = vec4(cc_apply(mix(rgb2, rgb1, u_blend)), u_color.a);
}
